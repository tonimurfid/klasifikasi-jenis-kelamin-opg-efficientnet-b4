"""Offline synthetic policy tests and in-memory archive tampering regressions.

Run: implementation/.venv/bin/python -B -m unittest discover -s
     implementation/tests -p test_experiment_archive_audit.py -v
No experiment modules, tensor libraries, network calls or training are allowed.
"""
from contextlib import contextmanager
import copy
import csv
import importlib.util
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tarfile
import unittest
from unittest.mock import patch
import builtins

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('experiment_archive_audit', ROOT / 'scripts/analyze_experiment_archive.py')
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


@contextmanager
def offline_guard():
    """Fail closed if verification accidentally reaches experiment or network code."""
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split('.')[0] in ('opg', 'torch', 'torchvision'):
            raise RuntimeError('audit must not import experiment/training code: ' + name)
        return original(name, *args, **kwargs)

    with patch('builtins.__import__', side_effect=guarded), \
         patch.object(socket, 'socket', side_effect=RuntimeError('network forbidden')), \
         patch.object(socket, 'create_connection', side_effect=RuntimeError('network forbidden')), \
         patch.object(subprocess, 'Popen', side_effect=RuntimeError('child process forbidden')):
        yield


def csv_bytes(rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


class SyntheticPolicyTests(unittest.TestCase):
    def setUp(self):
        self.worker = audit._Audit({}, None)
        self.worker.config = {'training': {'max_epochs': 5, 'early_stopping': {'patience': 2, 'min_delta': 0.0}},
            'data': {'expected_counts': {'fkg_ub': {'val': {'female': 2, 'male': 2}}}}}
        self.metrics = dict(tp=2, fp=0, fn=0, tn=2, n=4, female_support=2, male_support=2,
            accuracy=1.0, balanced_accuracy=1.0, precision=1.0, sensitivity=1.0,
            specificity=1.0, f1=1.0, auc_roc=1.0, undefined_reasons={})
        self.history = [dict(epoch=i, train_bce=1.0, val_bce=bce, val_metrics=copy.deepcopy(self.metrics),
                            checkpoint_selected=selected, stale_epochs=stale)
                        for i, bce, selected, stale in ((1, 1.0, True, 0), (2, .9, True, 1), (3, .9, False, 2))]
        self.run = dict(source='fkg_ub', best_epoch=2, val_bce=.9, val_metrics=self.metrics,
                        epochs_completed=3, early_stopped=True)

    def replay(self):
        with offline_guard():
            self.worker.replay(self.history, self.run, 'synthetic/history.jsonl')

    def test_bce_tie_break_saves_without_resetting_patience(self):
        self.replay()

    def test_equal_ba_bce_prefers_earlier_epoch(self):
        self.history[1]['val_bce'] = 1.0
        self.history[2]['val_bce'] = 1.0
        self.history[1]['checkpoint_selected'] = False
        self.run.update(best_epoch=1, val_bce=1.0)
        self.replay()

    def test_min_delta_is_not_the_checkpoint_tie_break(self):
        self.worker.config['training']['early_stopping']['min_delta'] = .3
        self.history[0]['val_metrics'].update(tp=1, fn=1, accuracy=.75, balanced_accuracy=.75,
                                            sensitivity=.5, f1=2 / 3)
        self.replay()  # BA increases .25: saves, but does not reset patience.

    def test_max_epochs_completion_without_early_stop(self):
        self.worker.config['training']['max_epochs'] = 2
        self.history.pop()
        self.run.update(epochs_completed=2, early_stopped=False)
        self.replay()

    def test_policy_tampering(self):
        cases = [('checkpoint_policy', lambda: self.history[1].update(checkpoint_selected=False)),
                 ('patience_policy', lambda: self.history[1].update(stale_epochs=0)),
                 ('history_epoch', lambda: self.history[1].update(epoch=3)),
                 ('history_result', lambda: self.run.update(best_epoch=3)),
                 ('history_result', lambda: self.run.update(early_stopped=False)),
                 ('invalid_number', lambda: self.history[0].update(train_bce=float('nan')))]
        for code, mutation in cases:
            self.setUp()
            mutation()
            with self.subTest(code=code), self.assertRaises(audit.AuditError) as caught:
                self.replay()
            self.assertEqual(caught.exception.code, code)

    def test_premature_completion_and_history_after_stop(self):
        self.history.pop()
        with self.assertRaises(audit.AuditError) as caught:
            self.replay()
        self.assertEqual(caught.exception.code, 'premature_completion')
        self.setUp()
        self.history.append(dict(self.history[-1], epoch=4))
        with self.assertRaises(audit.AuditError) as caught:
            self.replay()
        self.assertEqual(caught.exception.code, 'history_after_stop')

    def test_independent_confusion_and_pairwise_auc(self):
        result = audit.prediction_metrics([0, 1, 0, 1], [.1, .1, .8, .9], .5)
        self.assertEqual([result[k] for k in ('tp', 'fp', 'fn', 'tn')], [1, 1, 1, 1])
        self.assertEqual(result['auc_roc'], .625)
        self.assertEqual(result['balanced_accuracy'], .5)
        self.assertEqual(audit.prediction_metrics([0, 1], [.5, .5], .5)['auc_roc'], .5)
        self.assertIsNone(audit.prediction_metrics([0, 1], [.1, .2], .5)['precision'])

    def test_canonical_digest_filters_nested_internal_keys(self):
        expected = audit.sha(b'{"a":[{"b":2}]}')
        self.assertEqual(audit.configuration_digest({'a': [{'b': 2, '_cache': 5}], '_stage': 'x'}), expected)

    def test_strict_json_csv_and_paths(self):
        for raw in (b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":1e999}'):
            with self.subTest(raw=raw), self.assertRaises(audit.AuditError):
                audit.parse_json(raw, 'test.json')
        for raw in (b'a,a\n1,2\n', b'a,b\n1\n', b'a\n1,2\n'):
            with self.subTest(raw=raw), self.assertRaises(audit.AuditError):
                audit.parse_csv(raw, 'test.csv')
        for path in ('../x', '/x', 'a/../b', 'a//b', './x', 'C:/x', 'a\\b'):
            with self.subTest(path=path), self.assertRaises(audit.AuditError):
                audit.safe_path(path)

    def test_archive_duplicate_link_and_traversal_rejected_in_memory(self):
        for kind, expected in (('duplicate', 'duplicate_member'), ('link', 'member_type'), ('traversal', 'unsafe_path')):
            stream = io.BytesIO()
            with tarfile.open(fileobj=stream, mode='w:gz') as tar:
                member = tarfile.TarInfo('../outside' if kind == 'traversal' else 'safe/file')
                if kind == 'link':
                    member.type, member.linkname = tarfile.SYMTYPE, '/outside'
                else:
                    member.size = 1
                tar.addfile(member, None if kind == 'link' else io.BytesIO(b'x'))
                if kind == 'duplicate':
                    tar.addfile(member, io.BytesIO(b'y'))
            with patch.object(Path, 'read_bytes', return_value=stream.getvalue()), offline_guard():
                with self.subTest(kind=kind), self.assertRaises(audit.AuditError) as caught:
                    audit.read_archive(Path('synthetic.tar.gz'))
                self.assertEqual(caught.exception.code, expected)


@unittest.skipUnless(audit.ARCHIVE.is_file(), 'Read-only archive fixture unavailable')
class ArchiveTamperingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # All mutations below affect private in-memory byte mappings only.
        cls.original, cls.digest = audit.read_archive(audit.ARCHIVE)

    def setUp(self):
        self.files = dict(self.original)

    def name(self, suffix):
        return next(n for n in self.files if n.endswith(suffix))

    def edit(self, suffix, mutation):
        name = self.name(suffix)
        record = json.loads(self.files[name])
        mutation(record)
        self.files[name] = json.dumps(record, allow_nan=False).encode()

    def edit_prediction(self, mutation):
        name = self.name('/E1_baseline_1103.csv')
        rows = audit.parse_csv(self.files[name], name)
        mutation(rows)
        self.files[name] = csv_bytes(rows)
        self.edit('/results.json', lambda r: next(p for p in r['predictions']
                  if p['file'] == name.rsplit('/', 1)[1]).update(sha256=audit.sha(self.files[name])))

    def verify(self, **kwargs):
        with offline_guard():
            return audit.audit_members(self.files, **kwargs)

    def fails(self, code):
        with self.assertRaises(audit.AuditError) as caught:
            self.verify()
        self.assertEqual(caught.exception.code, code, str(caught.exception))
        self.assertEqual(set(caught.exception.to_dict()), {'code', 'location', 'message'})

    def test_real_archive_all_24_metrics_and_known_gradcam_warning(self):
        with patch.object(Path, 'write_bytes', side_effect=RuntimeError('writes forbidden')), \
             patch.object(Path, 'write_text', side_effect=RuntimeError('writes forbidden')), \
             patch.object(Path, 'mkdir', side_effect=RuntimeError('writes forbidden')):
            result = self.verify()
        self.assertEqual(result['status'], 'passed_with_warnings')
        self.assertEqual((result['evaluations'], result['search_runs'], result['unique_final_runs'], result['final_aliases']), (24, 8, 9, 3))
        self.assertTrue(result['source_bytes_verified'])
        self.assertTrue(result['frozen_test_membership_verified'])
        self.assertEqual(result['selected'], {'fkg_ub': 'C03', 'iium': 'C01'})
        comparison = result['gradcam_probability_comparison']
        self.assertEqual(comparison['class_and_checkpoint_agreements'], 32)
        self.assertEqual(len(result['warnings']), 32)
        self.assertEqual(comparison['max_absolute_difference'], 0.0074187517166137695)
        self.assertEqual({r['sample_id'] for r in comparison['maximum_slots']}, {'fkg_ub_000255'})
        self.assertEqual(result['checkpoint_verification']['present_files_verified'], 0)
        self.assertEqual(len(result['checkpoint_verification']['missing_files']), 17)
        self.assertFalse(result['checkpoint_verification']['weights_loaded'])
        self.assertEqual(self.files, self.original)

    def test_unavailable_local_inputs_are_explicit_limitations(self):
        result = self.verify(repo_root=None)
        self.assertFalse(result['source_bytes_verified'])
        self.assertFalse(result['frozen_test_membership_verified'])
        self.assertTrue(any('split_manifest unavailable' in s for s in result['limitations']))

    def test_eval_grid_duplicate_missing_and_unknown_seed(self):
        for mutation, code in ((lambda r: r['rows'].__setitem__(0, r['rows'][1]), 'duplicate_slot'),
                               (lambda r: r['rows'].pop(), 'grid_mismatch'),
                               (lambda r: r['rows'][0].update(seed=999), 'grid_mismatch'),
                               (lambda r: r['predictions'].pop(), 'grid_mismatch')):
            self.setUp()
            self.edit('/results.json', mutation)
            self.fails(code)

    def test_frozen_configuration_digest_and_mirror(self):
        for suffix in ('/frozen_config.yaml', '/experiment_frozen.yaml'):
            self.setUp()
            name = self.name(suffix)
            self.files[name] = self.files[name].replace(b'max_epochs: 25', b'max_epochs: 24')
            self.fails('config_digest')

    def test_recorded_source_identity(self):
        self.edit('/study.json', lambda r: r.update(source_sha256='0' * 64))
        self.fails('source_digest')

    def test_missing_run_slot_and_history_policy(self):
        del self.files[self.name('/search/fkg_ub/C01/seed_8128/result.json')]
        self.fails('grid_mismatch')
        self.setUp()
        name = self.name('/search/fkg_ub/C01/seed_8128/attempt_001/history.jsonl')
        rows = [json.loads(line) for line in self.files[name].splitlines()]
        rows[0]['checkpoint_selected'] = False
        self.files[name] = b'\n'.join(json.dumps(r).encode() for r in rows)
        self.fails('checkpoint_policy')

    def test_selection_payload_and_search_hashes(self):
        for mutation in (lambda r: r.update(candidate='C01'),
                         lambda r: r['search_results'].pop(),
                         lambda r: r['search_results'][0].update(sha256='0' * 64),
                         lambda r: r['hyperparameters'].update(learning_rate=.5)):
            self.setUp()
            self.edit('/selected_fkg_ub.json', mutation)
            self.fails('selection')

    def test_registry_and_evaluation_registry_binding(self):
        self.edit('/development_complete.json', lambda r: r['runs'].pop())
        self.fails('development_registry')
        self.setUp()
        self.edit('/results.json', lambda r: r.update(development_sha256='0' * 64))
        self.fails('evaluation_identity')

    def test_alias_requires_full_identity_not_only_checkpoint_hash(self):
        for code, mutation in (
                ('alias_identity', lambda r: r.update(best_epoch=999)),
                ('checkpoint_reference', lambda r: r.update(alias_of=None)),
                ('alias_identity', lambda r: r.update(alias_of='final/iium/baseline/seed_2207/result.json'))):
            self.setUp()
            self.edit('/final/iium/selected/seed_1103/result.json', mutation)
            self.fails(code)

    def test_eval_to_final_binding_and_csv_hash(self):
        self.edit('/results.json', lambda r: r['rows'][0].update(checkpoint_sha256='0' * 64))
        self.fails('evaluation_final_binding')
        self.setUp()
        self.files[self.name('/E1_baseline_1103.csv')] += b'\n'
        self.fails('prediction_hash')

    def test_rehashed_prediction_tampering(self):
        cases = [('duplicate_sample', lambda r: r[1].update(sample_id=r[0]['sample_id'])),
                 ('frozen_test_membership', lambda r: r[0].update(sample_id='invented_sample')),
                 ('probability_logit', lambda r: r[0].update(logit='100')),
                 ('invalid_number', lambda r: r[0].update(probability='nan')),
                 ('prediction_threshold', lambda r: r[0].update(prediction=str(1 - int(r[0]['prediction'])))),
                 ('prediction_identity', lambda r: r[0].update(alias_of='fake'))]
        for code, mutation in cases:
            self.setUp()
            self.edit_prediction(mutation)  # refresh hash: arithmetic/membership must catch it
            self.fails(code)

    def test_bce_and_auc_not_merely_confusion_matrix(self):
        self.edit('/results.json', lambda r: r['rows'][0].update(bce=.123))
        self.fails('prediction_bce')
        self.setUp()
        self.edit('/results.json', lambda r: r['rows'][0]['metrics'].update(auc_roc=.5))
        self.fails('prediction_metrics')

    def test_present_checkpoint_bytes_are_verified_without_deserialization(self):
        result = json.loads(self.files[self.name('/final/fkg_ub/baseline/seed_1103/result.json')])
        study = self.name('/study.json').rsplit('/', 1)[0]
        self.files[study + '/' + result['checkpoint']] = b'not a checkpoint'
        self.fails('checkpoint_bytes')

    def test_available_but_tampered_manifest_never_silently_skipped(self):
        name = 'docs/project/assets/adult_split_20260929/split_manifest.csv'
        self.files[name] = b'corrupted manifest'
        self.fails('manifest_hash')

    def test_paired_stats_binding_and_csv_coverage(self):
        for suffix, mutation, code in (
                ('/summary.json', lambda r: r.update(evaluation_sha256='0' * 64), 'report_binding'),
                ('/summary.json', lambda r: r['gaps'][0]['metrics']['accuracy'].update(sd=0.0), 'report_statistics')):
            self.setUp()
            self.edit(suffix, mutation)
            self.fails(code)
        for suffix in ('/per_run.csv', '/gaps.csv', '/per_scenario.csv'):
            self.setUp()
            name = self.name(suffix)
            rows = audit.parse_csv(self.files[name], name)
            rows.pop()
            self.files[name] = csv_bytes(rows)
            self.fails('report_csv')

    def test_gradcam_metadata_binding_and_missing_image(self):
        for key, value in (('checkpoint_sha256', '0' * 64), ('target_class', '9'), ('correct', 'bogus')):
            self.setUp()
            name = self.name('/metadata.csv')
            rows = audit.parse_csv(self.files[name], name)
            rows[0][key] = value
            self.files[name] = csv_bytes(rows)
            self.fails('gradcam_prediction_binding')
        self.setUp()
        del self.files[next(n for n in self.files if n.endswith('_overlay.png'))]
        self.fails('missing_member')

    def test_overlay_rendering_and_alias_image_equality(self):
        # Input/heatmap PNGs remain valid. Replace an overlay with a different
        # valid PNG so validation must inspect rendering, not just readability.
        name = next(n for n in self.files if n.endswith('_overlay.png'))
        self.files[name] = self.files[name.replace('_overlay.png', '_heatmap.png')]
        self.fails('gradcam_rendering')
        self.setUp()
        # Valid decoded pixels but different PNG bytes must fail alias identity.
        from PIL import Image
        from PIL.PngImagePlugin import PngInfo
        name = next(n for n in self.files if n.endswith('_iium_selected_1103_heatmap.png'))
        stream = io.BytesIO()
        info = PngInfo()
        info.add_text('tampered', 'same pixels, different artifact')
        with Image.open(io.BytesIO(self.files[name])) as image:
            image.save(stream, format='PNG', pnginfo=info)
        self.files[name] = stream.getvalue()
        self.fails('gradcam_alias_image')

    def test_optimized_python_keeps_checks_and_cli_warning_is_not_failure(self):
        code = """
import importlib.util, json, sys
s=importlib.util.spec_from_file_location('archive_tests', sys.argv[1])
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
files,_=m.audit.read_archive(m.audit.ARCHIVE)
with m.offline_guard():
    receipt=m.audit.audit_members(files)
    if receipt['status'] != 'passed_with_warnings': raise RuntimeError('warning lost')
    name=next(n for n in files if n.endswith('/results.json'))
    record=json.loads(files[name]);record['rows'].pop();files[name]=json.dumps(record).encode()
    try: m.audit.audit_members(files)
    except m.audit.AuditError as e:
        if e.code != 'grid_mismatch': raise
    else: raise RuntimeError('optimized validation disappeared')
print('optimized checks passed')
"""
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
        process = subprocess.run([sys.executable, '-B', '-O', '-c', code, __file__],
                                 capture_output=True, text=True, env=env, timeout=30)
        self.assertEqual(process.returncode, 0, process.stderr)
        with patch.object(audit, 'export_assets', side_effect=RuntimeError('unexpected write')), \
             patch('sys.stdout', new_callable=io.StringIO) as stdout, offline_guard():
            self.assertEqual(audit.main(['--check-only']), 0)
        self.assertEqual(json.loads(stdout.getvalue())['status'], 'passed_with_warnings')


if __name__ == '__main__':
    unittest.main()
