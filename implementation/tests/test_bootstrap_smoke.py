"""Bootstrap orchestration using stub tools only: no network, installs, or GPU."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'


class BootstrapSmokeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.impl = self.root / 'implementation'
        (self.impl / 'scripts').mkdir(parents=True)
        (self.impl / 'configs').mkdir()
        (self.impl / '.venv/bin').mkdir(parents=True)
        shutil.copy(SCRIPTS / 'bootstrap_smoke.sh', self.impl / 'scripts')
        self.script = self.impl / 'scripts/bootstrap_smoke.sh'
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        self.log = self.root / 'calls'
        self.env = dict(os.environ, PATH=f'{self.bin}:{os.environ["PATH"]}',
                        STUB_LOG=str(self.log))
        self.tool(self.bin / 'uv', '''#!/bin/sh
printf 'uv %s\n' "$*" >> "$STUB_LOG"
case "$*" in *'auth whoami'*) exit "${STUB_AUTH_EXIT:-0}" ;; esac
exit 0
''')
        self.tool(self.impl / '.venv/bin/python', '''#!/bin/sh
printf 'python %s\n' "$*" >> "$STUB_LOG"
case "$*" in *' opg validate '*) exit "${STUB_VALIDATE_EXIT:-0}" ;; esac
exit 0
''')

    @staticmethod
    def tool(path, content):
        path.write_text(content)
        path.chmod(0o755)

    def run_script(self, *args):
        return subprocess.run(['bash', str(self.script), *args], cwd='/tmp',
                              env=self.env, input='', capture_output=True, text=True)

    def calls(self):
        return self.log.read_text() if self.log.exists() else ''

    def test_syntax_and_help(self):
        subprocess.run(['bash', '-n', str(self.script)], check=True)
        self.assertEqual(self.run_script('--help').returncode, 0)
        self.assertFalse(self.log.exists())

    def test_success_fixed_revision_and_two_train_only_sources(self):
        result = self.run_script('--skip-setup')
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls()
        self.assertIn('--revision 06aef139164433fbb7b1005cab53bb1b126725c2', calls)
        self.assertIn('--verify-images', calls)
        self.assertEqual(calls.count(' opg preflight '), 2)
        self.assertIn('--source fkg_ub --device cuda --batch-size 8 --check-checkpoint', calls)
        self.assertIn('--source iium --device cuda --batch-size 8 --check-checkpoint', calls)
        for command in ('search', 'train-final', 'evaluate', 'freeze'):
            self.assertNotIn(f' opg {command}', calls)
        self.assertEqual(len(list((self.impl / 'outputs/bootstrap').glob('run_*/*.log'))), 3)

    def test_cpu_local_mode(self):
        result = self.run_script('--skip-setup', '--skip-download', '--cpu')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--device cpu --batch-size 1', self.calls())
        self.assertNotIn('uv ', self.calls())

    def test_validation_failure_blocks_preflight(self):
        self.env['STUB_VALIDATE_EXIT'] = '7'
        result = self.run_script('--skip-setup', '--skip-download')
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn(' opg preflight ', self.calls())

    def test_missing_auth_noninteractive_does_not_download(self):
        self.env['STUB_AUTH_EXIT'] = '1'
        result = self.run_script('--skip-setup')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('HF authentication required', result.stderr)
        self.assertNotIn('hf download', self.calls())

    def test_frozen_study_guard_before_tools(self):
        (self.impl / 'configs/experiment_frozen.yaml').touch()
        result = self.run_script('--skip-setup')
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.log.exists())

    def test_bad_batch_rejected_before_tools(self):
        for batch in ('0', '-1', 'bad', '129'):
            with self.subTest(batch=batch):
                self.assertEqual(self.run_script('--batch-size', batch).returncode, 2)
        self.assertFalse(self.log.exists())
