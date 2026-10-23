import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from opg.cli import ensure_launch_environment, run_preflight
from opg.config import load_config


class CLITests(unittest.TestCase):
    def test_reexec_preserves_supplied_arguments(self):
        argv = ["preflight", "--source", "iium", "--batch-size", "1"]
        with patch.dict("os.environ", {"PYTHONHASHSEED": "0"}), patch(
                "os.execve", side_effect=RuntimeError("intercepted")) as execute:
            with self.assertRaisesRegex(RuntimeError, "intercepted"):
                ensure_launch_environment(8128, argv)
        self.assertEqual(execute.call_args.args[1], [sys.executable, "-m", "opg", *argv])
        self.assertEqual(execute.call_args.args[2]["PYTHONHASHSEED"], "8128")
        self.assertEqual(execute.call_args.args[2]["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "ML dependencies required")
    def test_setup_failure_has_structured_report(self):
        root = Path(__file__).resolve().parents[2]
        config = load_config(root / "implementation/configs/preflight.yaml", stage="preflight")
        args = argparse.Namespace(source="fkg_ub", device="cpu", batch_size=1,
                                  threads=1, random_init=False, check_checkpoint=False)
        output = root / "implementation/outputs"
        output.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output) as directory:
            config["paths"]["output_root"] = str(Path(directory).relative_to(root))
            with patch("opg.cli.ensure_launch_environment"), patch("builtins.print"), patch(
                    "opg.reproducibility.configure_run", side_effect=RuntimeError("setup failed")):
                result = run_preflight(config, args, ["preflight", "--source", "fkg_ub"])
            report_path, = Path(directory).glob("preflight/*/report.json")
            report = json.loads(report_path.read_text())
            self.assertEqual(result, 1)
            self.assertEqual(report["status"], "failed")
            self.assertEqual(report["error"], "setup failed")
            self.assertFalse(report["test_predictions_created"])


if __name__ == "__main__":
    unittest.main()
