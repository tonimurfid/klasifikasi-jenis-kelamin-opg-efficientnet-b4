"""Checks for the code-only checkout and unchanged frozen training inputs."""

import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import unittest

from opg.config import load_config, resolve_path
from opg.reproducibility import locked_seeds


ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = ROOT / "docs/project/assets/adult_split_20260929"


class TrainingRepositoryTests(unittest.TestCase):
    def test_frozen_manifest_bytes_unchanged(self):
        expected = {
            "split_manifest.csv": "a18862b353691d9353cda5e1f47117076045fba4e5937b783a7889362c5825f0",
            "gradcam_examples.csv": "3a9fb73859187e5558fcf7b4998c6c33d3b046ee50991ed8843398372d98ee60",
            "split_summary.json": "177e1c2b3bd6a087c1c45c84c06c49f8b01a525abbbeb5348f5d817d6958dfa6",
        }
        for name, digest in expected.items():
            with self.subTest(file=name):
                self.assertEqual(hashlib.sha256((MANIFESTS / name).read_bytes()).hexdigest(), digest)

    def test_configs_and_seed_utility_resolve_committed_inputs(self):
        for name in ("experiment_draft.yaml", "preflight.yaml", "server.example.yaml"):
            config = load_config(ROOT / "implementation/configs" / name)
            for key in ("split_manifest", "split_summary", "gradcam_examples"):
                with self.subTest(config=name, key=key):
                    self.assertTrue(resolve_path(config, key).is_file())
        self.assertEqual(locked_seeds(), {
            "split": 20260929, "search": 8128, "final": (1103, 2207, 3301),
        })

    def test_readme_local_links_resolve(self):
        for readme in (ROOT / "README.md", ROOT / "implementation/README.md", MANIFESTS / "README.md"):
            for target in re.findall(r"\]\(([^)]+)\)", readme.read_text()):
                if "://" in target or target.startswith("#"):
                    continue
                with self.subTest(readme=readme, target=target):
                    self.assertTrue((readme.parent / target.split("#")[0]).exists())

    def test_tracked_tree_contains_only_training_files(self):
        if not shutil.which("git") or not (ROOT / ".git").exists():
            self.skipTest("Tracked-tree policy requires a Git checkout")
        paths = subprocess.check_output(
            ["git", "ls-files", "-z"], cwd=ROOT,
        ).decode().split("\0")
        excluded_tests = {
            "test_bab5_documentation.py", "test_bab6_documentation.py",
            "test_bab6_print_assets.py", "test_experiment_archive_audit.py",
            "test_qualitative_case_selection.py",
        }
        for path in filter(None, paths):
            with self.subTest(path=path):
                item = Path(path)
                self.assertTrue(
                    path in {"README.md", ".gitignore", ".gitattributes"}
                    or path.startswith("implementation/")
                    or path.startswith("docs/project/assets/adult_split_20260929/")
                )
                self.assertNotIn(item.suffix.lower(), {
                    ".pdf", ".docx", ".xlsx", ".zip", ".gz", ".png", ".jpg", ".jpeg", ".pt", ".pth",
                })
                if item.suffix.lower() == ".md":
                    self.assertEqual(item.name, "README.md")
                self.assertFalse(path.startswith("implementation/qualitative_gradcam_form/"))
                self.assertNotIn(item.name, excluded_tests)


if __name__ == "__main__":
    unittest.main()
