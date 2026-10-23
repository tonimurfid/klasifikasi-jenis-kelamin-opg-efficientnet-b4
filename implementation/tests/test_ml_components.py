"""Small CPU checks; only the B4 shape check constructs the full architecture."""

import copy
import math
import random
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from opg.config import load_config

try:
    import numpy as np
    from PIL import Image
    import torch
    from torch import nn
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipIf(torch is None, "Install the ML dependencies for CPU component checks")
class MLComponentsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.config = load_config(ROOT / "implementation/configs/preflight.yaml", stage="preflight")

    def image(self):
        return Image.frombytes("L", (11, 7), bytes((i * 31) % 256 for i in range(77)))

    def tiny_model(self):
        class TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.features = nn.Sequential(nn.Sequential(nn.Conv2d(3, 2, 1), nn.SiLU()),
                                              nn.AdaptiveAvgPool2d(1))
                self.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(2, 1))

            def forward(self, x):
                return self.classifier(self.features(x).flatten(1))
        return TinyModel()

    def test_eval_transform_preserves_padding_and_uses_no_rng(self):
        from opg.transforms import OPGTransform
        transform = OPGTransform(self.config)
        state = torch.get_rng_state()
        tensor = transform(Image.new("L", (20, 10), color=255))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(tuple(tensor.shape), (3, 380, 380))
        norm = self.config["preprocessing"]["normalization"]
        image = tensor * torch.tensor(norm["std"])[:, None, None] + torch.tensor(norm["mean"])[:, None, None]
        self.assertTrue(torch.allclose(image[:, 0, 0], torch.zeros(3), atol=1e-6))
        self.assertTrue(torch.allclose(image[:, 190, 190], torch.ones(3), atol=1e-6))
        self.assertTrue(torch.equal(tensor, transform(Image.new("L", (20, 10), color=255))))

    def test_seed_replays_train_augmentation(self):
        from opg.transforms import OPGTransform
        config = copy.deepcopy(self.config)
        config["preprocessing"]["augmentation"]["probabilities"] = dict.fromkeys(
            ["affine", "brightness", "contrast"], 1.0)
        transform = OPGTransform(config, training=True)
        torch.manual_seed(31)
        first = transform(self.image())
        torch.manual_seed(31)
        self.assertTrue(torch.equal(first, transform(self.image())))
        torch.manual_seed(32)
        self.assertFalse(torch.equal(first, transform(self.image())))

    def test_dataset_label_and_test_gate(self):
        from opg.data import OPGDataset, build_loader
        from opg.transforms import OPGTransform
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.png"
            self.image().save(path)
            record = SimpleNamespace(path=path, label=1, sample_id="synthetic", source="fkg_ub")
            sample = OPGDataset([record], OPGTransform(self.config))[0]
            self.assertEqual(sample["label"].dtype, torch.float32)
            self.assertEqual(sample["label"].item(), 1.0)
            self.assertEqual(sample["sample_id"], "synthetic")
        with self.assertRaisesRegex(ValueError, "explicit evaluation phase"):
            build_loader(self.config, "fkg_ub", "test", torch.Generator())

    def test_b4_shape_head_and_trainable_backbone(self):
        from opg.model import binary_logits, build_model, model_summary
        model = build_model(self.config, pretrained=False).eval()
        with torch.no_grad():
            logits = binary_logits(model, torch.zeros(1, 3, 380, 380))
        self.assertEqual(tuple(logits.shape), (1,))
        summary = model_summary(model)
        self.assertEqual(summary["head_in_features"], 1792)
        self.assertEqual(summary["parameters"], summary["trainable_parameters"])

    def test_normalization_must_match_weights(self):
        from opg.model import build_model
        config = copy.deepcopy(self.config)
        config["preprocessing"]["normalization"]["mean"][0] = 0.1
        with self.assertRaisesRegex(ValueError, "Normalization differs"):
            build_model(config, pretrained=False)

    def test_half_precision_probability_preserves_threshold_side(self):
        from opg.model import binary_probabilities
        probabilities = binary_probabilities(torch.tensor([-0.0002, 0.0, 0.0002], dtype=torch.float16))
        self.assertEqual(probabilities.dtype, torch.float32)
        self.assertLess(probabilities[0].item(), 0.5)
        self.assertEqual(probabilities[1].item(), 0.5)
        self.assertGreater(probabilities[2].item(), 0.5)

    def test_gradcam_on_actual_b4_spatial_head(self):
        from opg.gradcam import gradcam_maps
        from opg.model import build_model
        model = build_model(self.config, pretrained=False).eval()
        maps = gradcam_maps(model, torch.rand(1, 3, 380, 380), torch.tensor([1]), "features.8")
        self.assertEqual(tuple(maps.shape), (1, 380, 380))
        self.assertTrue(torch.isfinite(maps).all())
        self.assertTrue(((maps >= 0) & (maps <= 1)).all())

    def test_training_step_updates_backbone_and_head(self):
        from opg.engine import make_optimizer, train_step
        torch.manual_seed(1)
        model = self.tiny_model()
        before = model.features[0][0].weight.detach().clone()
        step = train_step(model, {"image": torch.rand(2, 3, 4, 4),
                                 "label": torch.tensor([0.0, 1.0])},
                          make_optimizer(model, self.config), "cpu")
        self.assertTrue(math.isfinite(step["loss"]))
        self.assertEqual(len(step["gradient_norms"]), 2)
        self.assertFalse(torch.equal(before, model.features[0][0].weight))

    def test_checkpoint_and_rng_roundtrip(self):
        from opg.engine import make_optimizer, save_checkpoint, load_checkpoint, train_step
        from opg.reproducibility import capture_rng_state, restore_rng_state
        model = self.tiny_model()
        optimizer = make_optimizer(model, self.config)
        train_step(model, {"image": torch.rand(2, 3, 4, 4), "label": torch.tensor([0.0, 1.0])},
                   optimizer, "cpu")
        generator = torch.Generator().manual_seed(8128)
        state = capture_rng_state(generator)
        expected = (random.random(), np.random.rand(), torch.rand(2), torch.rand(2, generator=generator))
        restore_rng_state(state, generator)
        actual = (random.random(), np.random.rand(), torch.rand(2), torch.rand(2, generator=generator))
        self.assertEqual(expected[:2], actual[:2])
        self.assertTrue(torch.equal(expected[2], actual[2]))
        self.assertTrue(torch.equal(expected[3], actual[3]))
        weights = model.classifier[1].weight.detach().clone()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            save_checkpoint(path, model, optimizer, generator, config={}, metadata={"seed": 8128})
            with self.assertRaises(FileExistsError):
                save_checkpoint(path, model, optimizer, generator, config={}, metadata={})
            with torch.no_grad():
                model.classifier[1].weight.zero_()
            metadata = load_checkpoint(path, model, optimizer, generator)
        self.assertEqual(metadata["seed"], 8128)
        self.assertTrue(torch.equal(weights, model.classifier[1].weight))


if __name__ == "__main__":
    unittest.main()
