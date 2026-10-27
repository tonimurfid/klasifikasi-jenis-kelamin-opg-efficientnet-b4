"""Shell setup guard tests; never installs packages or alters the environment."""
from pathlib import Path
import subprocess
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'setup_uv.sh'


class SetupUVTests(unittest.TestCase):
    def test_shell_syntax(self):
        subprocess.run(['bash', '-n', str(SCRIPT)], check=True)

    def test_help_from_other_working_directory(self):
        result = subprocess.run(['bash', str(SCRIPT), '--help'], cwd='/tmp',
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0)
        self.assertIn('never deleted', result.stdout)

    def test_rejects_invalid_arguments_before_install(self):
        for args in (['--backend', 'auto'], ['--backend'], ['--python', '3.11'],
                     ['--python', '3.13'], ['--unknown']):
            with self.subTest(args=args):
                result = subprocess.run(['bash', str(SCRIPT), *args],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 2)
