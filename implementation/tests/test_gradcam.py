"""Synthetic CPU-only Grad-CAM tests; never load a dataset or pretrained weights."""

import unittest

try:
    import numpy as np
    from PIL import Image
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError:
    torch = None


if torch is not None:
    class TinyCNN(nn.Module):
        def __init__(self, *, inplace=False, signed=False):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 2, 1, stride=2, bias=False),
                nn.SiLU(inplace=True) if inplace else nn.Identity(),
                nn.BatchNorm2d(2),
            )
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.classifier = nn.Sequential(nn.Dropout(0.8), nn.Linear(2, 1, bias=False))
            with torch.no_grad():
                self.features[0].weight.fill_(1)
                if signed:
                    self.features[0].weight[1].fill_(-1)
                self.classifier[1].weight.copy_(torch.tensor([[2., 1.]]))

        def forward(self, images):
            return self.classifier(self.pool(self.features(images)).flatten(1))


@unittest.skipIf(torch is None, "Install the ML dependencies for CPU Grad-CAM checks")
class GradCAMTests(unittest.TestCase):
    def setUp(self):
        from opg.gradcam import gradcam_maps, render_maps
        self.gradcam = gradcam_maps
        self.render = render_maps
        self.model = TinyCNN()
        self.images = torch.arange(1, 36, dtype=torch.float32).reshape(1, 1, 5, 7) / 35

    def assert_no_hooks(self, model):
        for module in model.modules():
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._backward_hooks)

    def test_binary_score_sign_and_exact_bilinear_resize(self):
        images = self.images.repeat(2, 1, 1, 1)
        maps = self.gradcam(self.model, images, torch.tensor([1., 0.]), "features.0")
        expected = F.interpolate(self.images[:, :, ::2, ::2], size=(5, 7),
                                 mode="bilinear", align_corners=False)[0, 0]
        expected = expected / expected.max()
        torch.testing.assert_close(maps[0], expected)
        self.assertGreater(maps[0].min().item(), 0)
        explicit = self.gradcam(self.model, images, torch.tensor([1., 0.]), "features.0",
                                normalization="per_image_max")
        self.assertTrue(torch.equal(maps, explicit))
        self.assertTrue(torch.equal(maps[1], torch.zeros(5, 7)))
        self.assertEqual(maps.shape, (2, 5, 7))
        self.assertFalse(maps.requires_grad)
        self.assertEqual(maps.device, images.device)
        self.assertTrue(torch.isfinite(maps).all())
        self.assertEqual(maps.min().item(), 0)
        self.assertEqual(maps.max().item(), 1)
        self.assert_no_hooks(self.model)

    def test_both_classes_localize_opposite_signed_evidence(self):
        model = TinyCNN(signed=True)
        images = torch.linspace(-1, 1, 35).reshape(1, 1, 5, 7).repeat(2, 1, 1, 1)
        maps = self.gradcam(model, images, torch.tensor([0, 1]), "features.0")
        self.assertGreater(maps[0, 0, 0].item(), maps[0, -1, -1].item())
        self.assertLess(maps[1, 0, 0].item(), maps[1, -1, -1].item())

    def test_preserves_parameters_buffers_gradients_modes_and_inputs(self):
        self.model.train()
        self.model.features[2].eval()  # Preserve deliberately mixed module modes.
        for parameter in self.model.parameters():
            parameter.grad = torch.full_like(parameter, 0.25)
        state = {key: value.clone() for key, value in self.model.state_dict().items()}
        grads = [parameter.grad.clone() for parameter in self.model.parameters()]
        modes = [module.training for module in self.model.modules()]
        self.images.requires_grad_(True)
        original = self.images.detach().clone()
        rng = torch.get_rng_state().clone()
        for _ in range(2):
            with torch.no_grad():
                maps = self.gradcam(self.model, self.images, torch.ones(1), "features.0")
            if _ == 0:
                first = maps
            else:
                self.assertTrue(torch.equal(first, maps))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for key, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(value, state[key]), key)
        for parameter, grad in zip(self.model.parameters(), grads):
            self.assertTrue(torch.equal(parameter.grad, grad))
        self.assertEqual(modes, [module.training for module in self.model.modules()])
        self.assertTrue(torch.equal(self.images, original))
        self.assertIsNone(self.images.grad)
        self.assertTrue(self.images.requires_grad)
        self.assert_no_hooks(self.model)

    def test_inplace_silu_and_frozen_model_under_inference_mode(self):
        model = TinyCNN(inplace=True).eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        with torch.inference_mode():
            images = self.images.clone()
            labels = torch.ones(1)
            for target in ("features.0", "features.1", "features"):
                maps = self.gradcam(model, images, labels, target)
                self.assertTrue(torch.isfinite(maps).all())
                self.assertGreater(maps.max().item(), 0)
        self.assertFalse(model.training)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        self.assertTrue(all(not parameter.requires_grad for parameter in model.parameters()))
        self.assert_no_hooks(model)

    def test_zero_maps_are_finite_zeros_for_both_normalizations(self):
        for normalization in ("per_image_max", "per_image_minmax"):
            maps = self.gradcam(self.model, torch.zeros_like(self.images), torch.ones(1),
                                "features.0", normalization=normalization)
            self.assertTrue(torch.isfinite(maps).all())
            self.assertTrue(torch.equal(maps, torch.zeros_like(maps)))
        with torch.no_grad():
            self.model.classifier[1].weight.zero_()
        for normalization in ("per_image_max", "per_image_minmax"):
            maps = self.gradcam(self.model, self.images, torch.ones(1), "features.0",
                                normalization=normalization)
            self.assertTrue(torch.equal(maps, torch.zeros_like(maps)))

    def test_default_constant_positive_maps_are_ones(self):
        for value in (1., 1e-12):
            maps = self.gradcam(self.model, torch.full_like(self.images, value),
                                torch.ones(1), "features.0")
            self.assertTrue(torch.isfinite(maps).all())
            torch.testing.assert_close(maps, torch.ones_like(maps))

    def test_explicit_minmax_normalization_and_constant_positive_zeros(self):
        maps = self.gradcam(self.model, self.images, torch.ones(1), "features.0",
                            normalization="per_image_minmax")
        expected = F.interpolate(self.images[:, :, ::2, ::2], size=(5, 7),
                                 mode="bilinear", align_corners=False)[0, 0]
        expected = (expected - expected.min()) / (expected.max() - expected.min())
        torch.testing.assert_close(maps[0], expected)
        self.assertEqual(maps.min().item(), 0)
        self.assertEqual(maps.max().item(), 1)
        maps = self.gradcam(self.model, torch.ones_like(self.images), torch.ones(1),
                            "features.0", normalization="per_image_minmax")
        self.assertTrue(torch.equal(maps, torch.zeros_like(maps)))

    def test_rejects_invalid_normalization_without_hooks_or_mode_changes(self):
        modes = [module.training for module in self.model.modules()]
        for normalization, error in ((None, TypeError), (1, TypeError),
                                     ("", ValueError), ("max", ValueError)):
            with self.subTest(normalization=normalization), self.assertRaises(error):
                self.gradcam(self.model, self.images, torch.ones(1), "features.0",
                             normalization=normalization)
            self.assert_no_hooks(self.model)
            self.assertEqual(modes, [module.training for module in self.model.modules()])

    def test_normalizes_each_image_independently_including_small_scores(self):
        images = torch.cat((self.images, self.images * 1e-12))
        for normalization in ("per_image_max", "per_image_minmax"):
            maps = self.gradcam(self.model, images, torch.ones(2), "features.0",
                                normalization=normalization)
            torch.testing.assert_close(maps[0], maps[1])

    def test_validation_rejects_invalid_types_shapes_values_and_targets(self):
        cases = [
            ([], torch.ones(1), "features.0", TypeError),
            (self.images.to(torch.int64), torch.ones(1), "features.0", TypeError),
            (self.images[0], torch.ones(1), "features.0", ValueError),
            (self.images[:0], torch.ones(0), "features.0", ValueError),
            (self.images * float("nan"), torch.ones(1), "features.0", ValueError),
            (self.images, [1], "features.0", TypeError),
            (self.images, torch.ones(1, dtype=torch.bool), "features.0", TypeError),
            (self.images, torch.ones(1, dtype=torch.complex64), "features.0", TypeError),
            (self.images, torch.ones(1, 1), "features.0", ValueError),
            (self.images, torch.ones(2), "features.0", ValueError),
            (self.images, torch.tensor([0.5]), "features.0", ValueError),
            (self.images, torch.tensor([2]), "features.0", ValueError),
            (self.images, torch.tensor([float("nan")]), "features.0", ValueError),
            (self.images, torch.ones(1), None, TypeError),
            (self.images, torch.ones(1), "", ValueError),
            (self.images, torch.ones(1), "features.99", ValueError),
            (self.images, torch.ones(1), "features.0.weight", ValueError),
        ]
        for images, labels, target, error in cases:
            with self.subTest(target=target, error=error, labels=labels):
                with self.assertRaises(error):
                    self.gradcam(self.model, images, labels, target)
                self.assert_no_hooks(self.model)
        with self.assertRaises(TypeError):
            self.gradcam(object(), self.images, torch.ones(1), "features.0")

    def test_failure_removes_hook_restores_modes_and_keeps_existing_hooks(self):
        def fail(_module, _inputs, _output):
            raise RuntimeError("synthetic forward failure")

        self.model.train()
        self.model.features[1].eval()
        modes = [module.training for module in self.model.modules()]
        existing = self.model.features[0].register_forward_hook(lambda *args: None)
        failing = self.model.classifier.register_forward_hook(fail)
        try:
            with self.assertRaisesRegex(RuntimeError, "synthetic forward failure"):
                self.gradcam(self.model, self.images, torch.ones(1), "features.0")
            self.assertEqual(len(self.model.features[0]._forward_hooks), 1)
            self.assertEqual(modes, [module.training for module in self.model.modules()])
        finally:
            existing.remove()
            failing.remove()
        self.assert_no_hooks(self.model)

    def test_invalid_activation_output_and_disconnected_target_cleanup(self):
        class BranchModel(nn.Module):
            def __init__(self, kind):
                super().__init__()
                self.target = nn.Identity()
                self.kind = kind

            def forward(self, images):
                if self.kind == "tuple":
                    self.target((images, images))
                elif self.kind == "vector":
                    self.target(images.mean(dim=(2, 3)))
                elif self.kind != "unused":
                    self.target(images * 2)
                if self.kind == "reused":
                    self.target(images * 3)
                if self.kind == "multiclass":
                    return images.mean(dim=(2, 3)).expand(-1, 2)
                return images.mean(dim=(2, 3))

        for kind in ("tuple", "vector", "unused", "disconnected", "reused", "multiclass"):
            model = BranchModel(kind)
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.gradcam(model, self.images, torch.ones(1), "target")
            self.assertTrue(model.training)
            self.assert_no_hooks(model)

    def test_one_dimensional_logits_and_unmodified_none_gradients(self):
        class FlatModel(TinyCNN):
            def forward(self, images):
                return super().forward(images).squeeze(1)

        model = FlatModel()
        self.gradcam(model, self.images, torch.ones(1), "features.0")
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_render_restoration_jet_endpoints_and_alpha(self):
        pixels = torch.tensor([[[0., 0.5, 1.]], [[1., 0.5, 0.]], [[0.25, 0.5, 0.75]]])
        mean, std = [0.2, 0.4, 0.6], [0.5, 0.25, 0.1]
        normalized = (pixels - torch.tensor(mean)[:, None, None]) / torch.tensor(std)[:, None, None]
        normalized.requires_grad_(True)
        cam = torch.tensor([[0., 0.5, 1.]], requires_grad=True)
        for alpha in (0., 0.4, 1.):
            heat, overlay, restored = self.render(normalized, cam, mean, std, alpha=alpha)
            for image in (heat, overlay, restored):
                self.assertIsInstance(image, Image.Image)
                self.assertEqual(image.mode, "RGB")
                self.assertEqual(image.size, (3, 1))
            expected_input = np.rint(pixels.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            np.testing.assert_allclose(np.asarray(restored), expected_input, atol=1)
            np.testing.assert_array_equal(np.asarray(heat), [[[0, 0, 128], [128, 255, 128], [128, 0, 0]]])
            if alpha == 0:
                np.testing.assert_array_equal(np.asarray(overlay), np.asarray(restored))
            elif alpha == 1:
                np.testing.assert_array_equal(np.asarray(overlay), np.asarray(heat))
            else:
                expected = (1 - alpha) * np.asarray(restored) + alpha * np.asarray(heat)
                np.testing.assert_allclose(np.asarray(overlay), expected, atol=1)
        self.assertIsNone(normalized.grad)
        self.assertIsNone(cam.grad)

    def test_render_grayscale_red_and_clipping(self):
        heat, overlay, restored = self.render(torch.tensor([[[-2., 0.5, 3.]]]),
                                             torch.tensor([[0., 0.5, 1.]]), [0.], [1.],
                                             colormap="red", alpha=1)
        np.testing.assert_array_equal(np.asarray(heat), [[[0, 0, 0], [128, 0, 0], [255, 0, 0]]])
        np.testing.assert_array_equal(np.asarray(overlay), np.asarray(heat))
        np.testing.assert_array_equal(np.asarray(restored), [[[0, 0, 0], [128, 128, 128], [255, 255, 255]]])

    def test_render_validation(self):
        image = torch.zeros(3, 2, 4)
        cam = torch.zeros(2, 4)
        cases = [
            {"image_tensor": image.numpy()}, {"image_tensor": image.to(torch.int64)},
            {"image_tensor": image.unsqueeze(0)}, {"image_tensor": torch.zeros(2, 2, 4)},
            {"image_tensor": image + float("inf")}, {"map": cam.numpy()},
            {"map": cam.to(torch.int64)}, {"map": cam.unsqueeze(0)},
            {"map": cam[:, :2]}, {"map": cam - 1}, {"map": cam + 1.1},
            {"map": cam + float("nan")}, {"alpha": -0.1}, {"alpha": 1.1},
            {"alpha": float("nan")}, {"alpha": float("inf")}, {"alpha": "0.4"},
            {"alpha": True}, {"mean": [0.]}, {"std": [1.]}, {"std": [1., 0., 1.]},
            {"std": [1., -1., 1.]}, {"mean": [0., float("nan"), 0.]},
            {"std": [1., float("inf"), 1.]}, {"colormap": "unknown"},
        ]
        defaults = dict(image_tensor=image, map=cam, mean=[0.] * 3, std=[1.] * 3)
        for overrides in cases:
            with self.subTest(overrides=overrides), self.assertRaises((TypeError, ValueError)):
                self.render(**(defaults | overrides))


if __name__ == "__main__":
    unittest.main()
