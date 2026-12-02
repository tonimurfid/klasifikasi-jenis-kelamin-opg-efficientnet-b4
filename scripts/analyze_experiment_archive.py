"""Offline archive audit. Callable APIs never extract, write, train or load weights.

The historical no-argument CLI exports documentation assets AFTER verification.
Use --check-only for read-only execution. Failures remain active under python -O.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
from html import escape
import io
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import statistics
import sys
import tarfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'hasil_eksperimen_analisis.tar.gz'
DESTINATION = ROOT / 'docs/project/assets/analisis_eksperimen_20261029'
SOURCES = ('fkg_ub', 'iium')
CONFIGURATIONS = ('baseline', 'selected')
SEEDS = (1103, 2207, 3301)
SCENARIOS = {'E1': {'model_source': 'fkg_ub', 'test_source': 'fkg_ub'},
             'E2': {'model_source': 'fkg_ub', 'test_source': 'iium'},
             'E3': {'model_source': 'iium', 'test_source': 'iium'},
             'E4': {'model_source': 'iium', 'test_source': 'fkg_ub'}}
COUNT_METRICS = ('tp', 'fp', 'fn', 'tn', 'n', 'female_support', 'male_support')
RATE_METRICS = ('accuracy', 'balanced_accuracy', 'precision', 'sensitivity',
                'specificity', 'f1', 'auc_roc')
# Explicit numerical consistency tolerances for float32 GPU output. These do
# not assert inference reproducibility. Grad-CAM uses batch size one, not eight.
PROBABILITY_ATOL = 1e-7
BCE_ATOL = BCE_RTOL = 1e-6
CAM_PROBABILITY_ATOL = 1e-6


class AuditError(ValueError):
    """Fail-fast diagnostic with stable code, artifact location and explanation."""

    def __init__(self, code, location, message):
        self.code, self.location, self.message = code, str(location), message
        super().__init__(f'{code}: {location}: {message}')

    def to_dict(self):
        return dict(code=self.code, location=self.location, message=self.message)


def require(condition, code, location, message):
    if not condition:
        raise AuditError(code, location, message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False)


def configuration_digest(config):
    """Independent effective-JSON digest, recursively excluding internal keys."""
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items() if not k.startswith('_')}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return value
    return sha(canonical(clean(config)).encode('utf-8'))


def equal(actual, expected, code, location):
    require(canonical(actual) == canonical(expected), code, location,
            'record differs from independently reconstructed value')


def safe_path(name):
    require(isinstance(name, str) and bool(name) and '\\' not in name
            and '\x00' not in name and not PureWindowsPath(name).drive
            and not PurePosixPath(name).is_absolute()
            and all(p not in ('', '.', '..') for p in name.split('/')),
            'unsafe_path', str(name), 'expected canonical relative POSIX path')
    return name


def number(value, location, low=None, high=None, integer=False, text=False):
    if text:
        require(isinstance(value, str), 'invalid_number', location, 'expected CSV number')
        if integer:
            require(bool(re.fullmatch(r'-?\d+', value)), 'invalid_number', location, 'expected integer')
        value = int(value) if integer else float(value)
    require(type(value) in ((int,) if integer else (int, float)) and math.isfinite(value)
            and (low is None or value >= low) and (high is None or value <= high),
            'invalid_number', location, 'expected finite number in permitted range')
    return value


def digest_string(value, location):
    require(isinstance(value, str) and bool(re.fullmatch(r'[0-9a-f]{64}', value)),
            'invalid_digest', location, 'expected lowercase SHA-256')


def unique_mapping(pairs):
    result = {}
    for key, value in pairs:
        require(isinstance(key, str) and key not in result, 'duplicate_key', str(key),
                'mapping keys must be unique strings')
        result[key] = value
    return result


class UniqueLoader(yaml.SafeLoader):
    pass


def yaml_mapping(loader, node):
    return unique_mapping([(loader.construct_object(k), loader.construct_object(v))
                           for k, v in node.value])


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, yaml_mapping)


def parse_json(data, location):
    try:
        def reject_constant(value):
            raise ValueError(f'nonfinite JSON constant {value}')
        result = json.loads(data, object_pairs_hook=unique_mapping, parse_constant=reject_constant)
        canonical(result)  # also rejects overflowing floats such as 1e999
        return result
    except (ValueError, UnicodeError, RecursionError) as exc:
        if isinstance(exc, AuditError):
            raise AuditError(exc.code, location, exc.message) from exc
        raise AuditError('invalid_json', location, str(exc)) from exc


def parse_csv(data, location):
    reader = csv.DictReader(io.StringIO(data.decode('utf-8-sig'), newline=''), strict=True)
    header = reader.fieldnames
    require(header and len(set(header)) == len(header) and all(header), 'csv_schema', location,
            'missing/duplicate CSV column names')
    rows = list(reader)
    require(bool(rows) and all(None not in r and None not in r.values() for r in rows),
            'csv_schema', location, 'empty table or malformed row width')
    return rows


def read_archive(archive):
    """Read entirely in memory; reject duplicates, traversal, links and devices."""
    try:
        payload = Path(archive).read_bytes()
        files, seen = {}, set()
        with tarfile.open(fileobj=io.BytesIO(payload), mode='r:*') as tar:
            for member in tar.getmembers():
                name = member.name.rstrip('/') if member.isdir() else member.name
                safe_path(name)
                require(name not in seen, 'duplicate_member', name, 'duplicate archive path')
                seen.add(name)
                require(member.isfile() or member.isdir(), 'member_type', name,
                        'only regular files and directories are supported')
                if member.isfile():
                    files[name] = tar.extractfile(member).read()
        return files, sha(payload)
    except (OSError, tarfile.TarError, EOFError) as exc:
        raise AuditError('invalid_archive', archive, str(exc)) from exc


def metrics_from_counts(tp, fp, fn, tn, auc):
    """Independent confusion arithmetic; AUC requires raw validation/test scores."""
    male, female = tp + fn, tn + fp
    reasons = {}

    def ratio(key, numerator, denominator, reason):
        if not denominator:
            reasons[key] = reason
            return None
        return numerator / denominator

    precision = ratio('precision', tp, tp + fp, 'No predicted male samples (TP+FP=0)')
    sensitivity = ratio('sensitivity', tp, male, 'No male labels (TP+FN=0)')
    specificity = ratio('specificity', tn, female, 'No female labels (TN+FP=0)')
    ba = None if not male or not female else (sensitivity + specificity) / 2
    if ba is None:
        reasons['balanced_accuracy'] = 'Both female and male labels are required'
        reasons['auc_roc'] = 'Both female and male labels are required'
    f1 = ratio('f1', 2 * tp, 2 * tp + fp + fn,
               'No male labels or predicted male samples (2*TP+FP+FN=0)')
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, n=male + female,
                female_support=female, male_support=male, accuracy=(tp + tn) / (male + female),
                balanced_accuracy=ba, precision=precision, sensitivity=sensitivity,
                specificity=specificity, f1=f1, auc_roc=auc, undefined_reasons=reasons)


def prediction_metrics(labels, probabilities, threshold):
    tp = fp = fn = tn = 0
    for label, probability in zip(labels, probabilities):
        if probability >= threshold:
            tp += label
            fp += 1 - label
        else:
            fn += label
            tn += 1 - label
    # Intentionally brute-force pairwise oracle, NOT production rank-AUC code.
    positive = [p for y, p in zip(labels, probabilities) if y]
    negative = [p for y, p in zip(labels, probabilities) if not y]
    auc = (sum((a > b) + .5 * (a == b) for a in positive for b in negative)
           / (len(positive) * len(negative))) if positive and negative else None
    return metrics_from_counts(tp, fp, fn, tn, auc)


class _Audit:
    def __init__(self, files, repo_root):
        self.files = dict(files)
        self.repo_root = Path(repo_root).resolve() if repo_root is not None else None
        self.location = 'archive'
        self.findings = []
        self.cam_comparisons = []
        self.limitations = [
            'Recorded checkpoint digests/references are checked; missing checkpoint bytes cannot be verified. '
            'No weights are deserialized and no inference/training is rerun.',
            'History metrics are checked against confusion counts and policy; without validation predictions, '
            'validation AUC/BCE and training BCE cannot be independently recomputed.',
            'Source image pixels and Grad-CAM gradients/activation/heatmap correctness are not re-audited. '
            'PNG readability, dimensions, quantized overlay blending, input equality and alias image bytes are checked. '
            'Colored pixels do not establish a nonzero/correct activation map.',
            'Internal hash consistency is not authenticity or proof of execution; coherent rewrites require '
            'an external trusted archive digest/signature to detect.']

    def read(self, name):
        self.location = safe_path(name)
        require(name in self.files, 'missing_member', name, 'required artifact absent')
        return self.files[name]

    def obj(self, name):
        result = parse_json(self.read(name), name)
        require(isinstance(result, dict), 'record_schema', name, 'expected JSON object')
        return result

    def csv(self, name):
        return parse_csv(self.read(name), name)

    def only(self, suffix):
        matches = [n for n in self.files if n.startswith(self.study + '/') and n.endswith(suffix)]
        require(len(matches) == 1, 'ambiguous_member', suffix,
                f'expected exactly one matching artifact, found {len(matches)}')
        return matches[0]

    def index(self, rows, keys, expected, location):
        indexed = {}
        for row in rows:
            key = tuple(row[k] for k in keys)
            require(key not in indexed, 'duplicate_slot', location, f'duplicate identity {key}')
            indexed[key] = row
        require(set(indexed) == set(expected), 'grid_mismatch', location,
                f'slot grid differs: missing={set(expected) - set(indexed)}, extra={set(indexed) - set(expected)}')
        return indexed

    def optional_input(self, path_key, hash_key):
        name = safe_path(self.config['paths'][path_key])
        data = self.files.get(name)
        if self.repo_root is not None:
            path = (self.repo_root / name).resolve()
            require(path.is_relative_to(self.repo_root), 'unsafe_path', name, 'local input escapes repository')
            if path.is_file():
                local = path.read_bytes()
                if data is not None:
                    equal(sha(local), sha(data), 'manifest_hash', name)
                data = local
        if data is None:
            self.limitations.append(f'{path_key} unavailable: its membership/content checks were not performed.')
            return None
        equal(sha(data), self.config['data'][hash_key], 'manifest_hash', name)
        return parse_csv(data, name)

    def identity(self):
        studies = [n for n in self.files if n.endswith('/study.json')]
        require(len(studies) == 1, 'study_grid', 'archive', 'expected exactly one study')
        self.study = studies[0].rsplit('/', 1)[0]
        self.study_record = self.obj(studies[0])
        name = self.study + '/frozen_config.yaml'
        self.config = yaml.load(self.read(name), Loader=UniqueLoader)
        c = self.config
        self.config_sha = configuration_digest(c)
        equal(self.study_record['configuration_sha256'], self.config_sha, 'config_digest', name)
        expected_study = safe_path(c['paths']['output_root']) + '/study_' + self.config_sha[:16]
        equal(self.study, expected_study, 'study_identity', self.study)
        for key in ('inclusion_sha256', 'split_sha256'):
            equal(self.study_record[key], c['data'][key], 'study_identity', studies[0])
        digest_string(self.study_record['source_sha256'], studies[0])
        for mirror in [n for n in self.files if n.endswith('/experiment_frozen.yaml')]:
            equal(configuration_digest(yaml.load(self.read(mirror), Loader=UniqueLoader)),
                  self.config_sha, 'config_digest', mirror)
        self.source_verified = False
        if self.repo_root is not None:
            source_dir = self.repo_root / 'implementation/src/opg'
            sources = sorted(source_dir.glob('*.py'))
            if sources:
                payload = b''.join(p.name.encode() + b'\x00' + p.read_bytes() + b'\x00' for p in sources)
                equal(sha(payload), self.study_record['source_sha256'], 'source_digest', source_dir)
                self.source_verified = True
        if not self.source_verified:
            self.limitations.append('Experiment source files unavailable: source SHA-256 is only cross-referenced.')
        for actual, expected in ((c['data']['sources'], list(SOURCES)),
                (c['data']['label_encoding'], {'female': 0, 'male': 1}),
                (c['evaluation']['scenarios'], SCENARIOS),
                (c['reproducibility']['final_seeds'], list(SEEDS)),
                (c['reproducibility']['search_seed'], 8128), (c['evaluation']['threshold'], .5),
                (c['planning_only'], False), (c['execution_enabled'], True),
                (c['training']['checkpoint'], {'primary_metric': 'val_balanced_accuracy', 'primary_mode': 'max',
                 'tie_breakers': ['val_bce_ascending', 'epoch_ascending']}),
                (c['training']['objective'], {'name': 'BCEWithLogitsLoss', 'reduction': 'mean',
                 'class_weights': None, 'pos_weight': None}),
                (c['search']['candidate_tie_breakers'], ['val_bce_ascending', 'candidate_order_ascending'])):
            equal(actual, expected, 'protocol', name)
        early = c['training']['early_stopping']
        for key, value in {'monitor': 'val_balanced_accuracy', 'mode': 'max',
                           'reset_patience_on_bce_tie_break': False}.items():
            equal(early[key], value, 'protocol', name)
        number(early['patience'], name, low=1, integer=True)
        number(early['min_delta'], name, low=0)
        number(c['training']['max_epochs'], name, low=1, integer=True)
        candidates = c['search']['candidates']
        require(len(candidates) == 4, 'protocol', name, 'expected four ordered search candidates')
        self.candidates = {}
        for candidate in candidates:
            cid = candidate['id']
            require(isinstance(cid, str) and re.fullmatch(r'[A-Za-z0-9_-]+', cid)
                    and cid not in self.candidates, 'protocol', name, 'invalid/duplicate candidate ID')
            params = {k: number(candidate[k], name, low=0) for k in ('learning_rate', 'weight_decay')}
            require(params['learning_rate'] > 0 and params not in self.candidates.values(),
                    'protocol', name, 'invalid/duplicate candidate parameters')
            self.candidates[cid] = params

    def check_metrics(self, metrics, source, split, location):
        for key in COUNT_METRICS:
            number(metrics[key], location, low=0, integer=True)
        for key in RATE_METRICS:
            if metrics[key] is not None:
                number(metrics[key], location, low=0, high=1)
        support = self.config['data']['expected_counts'][source][split]
        equal(metrics['female_support'], support['female'], 'metric_support', location)
        equal(metrics['male_support'], support['male'], 'metric_support', location)
        require(metrics['auc_roc'] is not None, 'metric_value', location, 'both classes require AUC')
        equal(metrics, metrics_from_counts(*(metrics[k] for k in ('tp', 'fp', 'fn', 'tn')),
                                          metrics['auc_roc']), 'metric_consistency', location)

    def replay(self, history, run, location):
        early = self.config['training']['early_stopping']
        maximum = self.config['training']['max_epochs']
        require(0 < len(history) <= maximum, 'history_length', location, 'invalid completed epoch count')
        best_key, best_ba, best, stale, stop = None, -math.inf, None, 0, False
        for epoch, row in enumerate(history, 1):
            require(not stop, 'history_after_stop', location, 'history continues after patience exhausted')
            equal(row['epoch'], epoch, 'history_epoch', location)
            number(row['train_bce'], location, low=0)
            bce = number(row['val_bce'], location, low=0)
            self.check_metrics(row['val_metrics'], run['source'], 'val', location)
            ba = row['val_metrics']['balanced_accuracy']
            key = (-ba, bce, epoch)
            selected = best_key is None or key < best_key
            equal(row['checkpoint_selected'], selected, 'checkpoint_policy', location)
            if selected:
                best_key, best = key, row
            if ba > best_ba + early['min_delta']:
                best_ba, stale = ba, 0
            else:
                stale += 1
            equal(row['stale_epochs'], stale, 'patience_policy', location)
            stop = stale >= early['patience']
        require(stop or len(history) == maximum, 'premature_completion', location,
                'completed run ends before early stopping or max_epochs')
        for key, value in {'epochs_completed': len(history), 'early_stopped': stop,
                           'best_epoch': best['epoch'], 'val_bce': best['val_bce'],
                           'val_metrics': best['val_metrics']}.items():
            equal(run[key], value, 'history_result', location + ':' + key)

    def run_path(self, kind, source, configuration, seed):
        return f'{kind}/{source}/{configuration}/seed_{seed}/result.json'

    def runs_and_selections(self):
        expected = {(kind, source, configuration, seed)
                    for kind in ('search', 'final') for source in SOURCES
                    for configuration in (self.candidates if kind == 'search' else CONFIGURATIONS)
                    for seed in ((8128,) if kind == 'search' else SEEDS)}
        names = [n for n in self.files if n.startswith(self.study + '/') and n.endswith('/result.json')]
        records = [self.obj(n) for n in names]
        self.runs = self.index(records, ('kind', 'source', 'configuration', 'seed'), expected, 'runs')
        self.checkpoints = {}
        for name, run in zip(names, records):
            key = tuple(run[k] for k in ('kind', 'source', 'configuration', 'seed'))
            kind, source, configuration, seed = key
            equal(name, self.study + '/' + self.run_path(*key), 'run_identity', name)
            equal(run['status'], 'completed', 'run_status', name)
            equal(run['configuration_sha256'], self.config_sha, 'run_identity', name)
            equal(run['environment']['implementation_source_sha256'], self.study_record['source_sha256'],
                  'source_identity', name)
            for package, version in self.config['runtime']['software_versions'].items():
                equal(run['environment'][package], version, 'environment_identity', name)
            digest_string(run['pretrained_weights_sha256'], name)
            full = self.study + '/' + safe_path(run['checkpoint'])
            digest_string(run['checkpoint_sha256'], name)
            if full in self.checkpoints:
                equal(self.checkpoints[full], run['checkpoint_sha256'], 'checkpoint_reference', name)
            self.checkpoints[full] = run['checkpoint_sha256']
            if run['alias_of'] is None:
                parent = name.rsplit('/', 1)[0]
                attempt = full.rsplit('/', 1)[0]
                require(re.fullmatch(re.escape(parent) + r'/attempt_\d{3}/best\.pt', full),
                        'checkpoint_reference', name, 'checkpoint must belong to this run attempt')
                number(int(attempt.rsplit('_', 1)[1]), name, low=1,
                       high=1 + self.config['training']['failed_run_policy']['max_infrastructure_retries'], integer=True)
                history_name = attempt + '/history.jsonl'
                history = [parse_json(line, history_name) for line in self.read(history_name).splitlines()]
                self.replay(history, run, history_name)
                equal(self.obj(attempt + '/status.json'), run, 'attempt_status', name)
                effective = yaml.load(self.read(attempt + '/effective_config.yaml'), Loader=UniqueLoader)
                expected_config = dict(self.config, training=dict(self.config['training'], baseline=run['hyperparameters']))
                equal(effective, expected_config, 'effective_config', attempt)
            else:
                require(kind == 'final' and configuration == 'selected', 'alias_policy', name,
                        'only final selected slots may alias their baseline')
        self.selections = {}
        for source in SOURCES:
            candidates = [self.runs['search', source, cid, 8128] for cid in self.candidates]
            for run in candidates:
                equal(run['alias_of'], None, 'alias_policy', source)
                equal(run['hyperparameters'], self.candidates[run['configuration']], 'hyperparameters', source)
            winner = min(enumerate(candidates), key=lambda pair: (
                -pair[1]['val_metrics']['balanced_accuracy'], pair[1]['val_bce'], pair[0]))[1]
            refs = [{'result': self.run_path('search', source, cid, 8128),
                     'sha256': sha(self.read(self.study + '/' + self.run_path('search', source, cid, 8128)))}
                    for cid in self.candidates]
            payload = {'source': source, 'configuration_sha256': self.config_sha,
                       'candidate': winner['configuration'], 'hyperparameters': winner['hyperparameters'],
                       'val_metrics': winner['val_metrics'], 'val_bce': winner['val_bce'], 'search_results': refs}
            equal(self.obj(self.study + f'/selected_{source}.json'), payload, 'selection', source)
            self.selections[source] = payload
            for configuration in CONFIGURATIONS:
                parameters = (self.config['training']['baseline'] if configuration == 'baseline'
                              else payload['hyperparameters'])
                for seed in SEEDS:
                    run = self.runs['final', source, configuration, seed]
                    equal(run['hyperparameters'], parameters, 'hyperparameters', self.run_path('final', source, configuration, seed))
                    baseline = self.runs['final', source, 'baseline', seed]
                    if configuration == 'selected' and parameters == self.config['training']['baseline']:
                        alias = dict(baseline, configuration='selected',
                                     alias_of=self.run_path('final', source, 'baseline', seed))
                        equal(run, alias, 'alias_identity', source)
                    else:
                        equal(run['alias_of'], None, 'alias_policy', source)
        registry = {'configuration_sha256': self.config_sha,
                    'selections': {s: sha(self.read(self.study + f'/selected_{s}.json')) for s in SOURCES},
                    'runs': [{'result': self.run_path('final', s, c, seed),
                              'sha256': sha(self.read(self.study + '/' + self.run_path('final', s, c, seed)))}
                             for s in SOURCES for c in CONFIGURATIONS for seed in SEEDS]}
        equal(self.obj(self.study + '/development_complete.json'), registry, 'development_registry', self.study)
        self.development_sha = sha(self.read(self.study + '/development_complete.json'))
        self.present_checkpoints = 0
        for name, digest in self.checkpoints.items():
            if name in self.files:
                equal(sha(self.read(name)), digest, 'checkpoint_bytes', name)
                self.present_checkpoints += 1

    def unique_ids(self, rows, location):
        indexed = {}
        for row in rows:
            sid = row['sample_id']
            require(isinstance(sid, str) and bool(re.fullmatch(r'[A-Za-z0-9_-]+', sid)),
                    'sample_identity', location, 'unsafe/empty sample ID')
            require(sid not in indexed, 'duplicate_sample', location, 'duplicate sample ID')
            indexed[sid] = row
        return indexed

    def manifests(self):
        self.split = self.examples = None
        common = ('source', 'label', 'split_group_id', 'sha256')
        rows = self.optional_input('split_manifest', 'split_sha256')
        inclusion = self.optional_input('inclusion_manifest', 'inclusion_sha256')
        examples = self.optional_input('gradcam_examples', 'gradcam_examples_sha256')
        if rows is not None:
            self.split = self.unique_ids(rows, 'split_manifest')
            groups, hashes, counts = {}, set(), Counter()
            for row in rows:
                source, label, split = row['source'], row['label'], row['split']
                require(source in SOURCES and label in ('female', 'male') and split in ('train', 'val', 'test'),
                        'manifest_identity', row['sample_id'], 'unknown source/label/split')
                group = row['split_group_id']
                require(bool(group), 'manifest_group', row['sample_id'], 'empty split group')
                if group in groups:
                    equal(groups[group], (source, label, split), 'group_leakage', group)
                groups[group] = (source, label, split)
                digest_string(row['sha256'], row['sample_id'])
                require(row['sha256'] not in hashes, 'duplicate_image_hash', row['sample_id'], 'duplicate frozen image hash')
                hashes.add(row['sha256'])
                counts[source, split, label] += 1
            equal(len(rows), self.config['data']['expected_images'], 'manifest_count', 'split_manifest')
            equal(len(groups), self.config['data']['expected_groups'], 'manifest_count', 'split_manifest')
            for source in SOURCES:
                for split in ('train', 'val', 'test'):
                    for label in ('female', 'male'):
                        equal(counts[source, split, label], self.config['data']['expected_counts'][source][split][label],
                              'manifest_count', 'split_manifest')
        if inclusion is not None:
            included = self.unique_ids(inclusion, 'inclusion_manifest')
            for row in inclusion:
                number(row['age_years'], row['sample_id'], low=self.config['data']['minimum_age_years'], text=True)
            if self.split is not None:
                equal(sorted(included), sorted(self.split), 'manifest_join', 'inclusion_manifest')
                for sid in included:
                    equal({k: included[sid][k] for k in common}, {k: self.split[sid][k] for k in common},
                          'manifest_join', sid)
        if examples is not None:
            self.examples = self.unique_ids(examples, 'gradcam_examples')
            equal(len(examples), self.config['gradcam']['expected_unique_images'], 'gradcam_grid', 'gradcam_examples')
            if self.split is not None:
                for row in examples:
                    sid = row['sample_id']
                    require(sid in self.split and self.split[sid]['split'] == 'test', 'gradcam_membership', sid,
                            'Grad-CAM example is not a frozen test sample')
                    for key in ('source', 'label'):
                        equal(row[key], self.split[sid][key], 'gradcam_membership', sid)
                    equal(row['image_sha256'], self.split[sid]['sha256'], 'gradcam_membership', sid)
                    equal(row['selection_sha256'], sha(f"{row['source']}|{sid}".encode()),
                          'gradcam_membership', sid)
                expected_ids = set()
                for source in SOURCES:
                    for label in ('female', 'male'):
                        candidates = [sid for sid, r in self.split.items()
                                      if (r['source'], r['label'], r['split']) == (source, label, 'test')]
                        candidates.sort(key=lambda sid: (sha(f'{source}|{sid}'.encode()), sid))
                        expected_ids.update(candidates[:2])
                equal(sorted(self.examples), sorted(expected_ids), 'gradcam_membership', 'frozen example selection')

    def evaluations(self):
        self.evaluation_name = self.only('/results.json')
        evaluation = self.obj(self.evaluation_name)
        base = self.evaluation_name.rsplit('/', 1)[0]
        equal(evaluation['configuration_sha256'], self.config_sha, 'evaluation_identity', base)
        equal(evaluation['development_sha256'], self.development_sha, 'evaluation_identity', base)
        expected = {(s, c, seed) for s in SCENARIOS for c in CONFIGURATIONS for seed in SEEDS}
        keys = ('scenario', 'configuration', 'seed')
        self.evaluations_by_slot = self.index(evaluation['rows'], keys, expected, base)
        entries = self.index(evaluation['predictions'], keys, expected, base)
        self.predictions, identities, cached = {}, {}, {}
        for key, row in self.evaluations_by_slot.items():
            scenario, configuration, seed = key
            spec = SCENARIOS[scenario]
            run = self.runs['final', spec['model_source'], configuration, seed]
            identity = dict(scenario=scenario, configuration=configuration, seed=seed, **spec,
                            checkpoint_sha256=run['checkpoint_sha256'], alias_of=run['alias_of'])
            equal({k: row[k] for k in identity}, identity, 'evaluation_final_binding', str(key))
            entry = entries[key]
            filename = f'{scenario}_{configuration}_{seed}.csv'
            equal(entry['file'], filename, 'prediction_reference', base)
            name = base + '/' + filename
            equal(sha(self.read(name)), entry['sha256'], 'prediction_hash', name)
            predictions = self.csv(name)
            by_id = self.unique_ids(predictions, name)
            target = spec['test_source']
            support = self.config['data']['expected_counts'][target]['test']
            equal(len(predictions), sum(support.values()), 'prediction_membership', name)
            observed = {}
            labels, probabilities, losses = [], [], []
            for p in predictions:
                for k, value in identity.items():
                    equal(p[k], 'NA' if value is None else str(value), 'prediction_identity', name + ':' + k)
                label = number(p['label'], name, low=0, high=1, integer=True, text=True)
                probability = number(p['probability'], name, low=0, high=1, text=True)
                logit = number(p['logit'], name, text=True)
                exponential = math.exp(-abs(logit))
                sigmoid = 1 / (1 + exponential) if logit >= 0 else exponential / (1 + exponential)
                require(abs(probability - sigmoid) <= PROBABILITY_ATOL, 'probability_logit', name,
                        'probability differs from sigmoid(logit) beyond float32 tolerance')
                equal(p['prediction'], str(int(probability >= .5)), 'prediction_threshold', name)
                labels.append(label)
                probabilities.append(probability)
                losses.append(max(logit, 0) - logit * label + math.log1p(exponential))
                observed[p['sample_id']] = label
            if target in identities:
                equal(observed, identities[target], 'prediction_membership', name)
            identities[target] = observed
            if self.split is not None:
                frozen = {sid: int(p['label'] == 'male') for sid, p in self.split.items()
                          if p['source'] == target and p['split'] == 'test'}
                equal(observed, frozen, 'frozen_test_membership', name)
            metrics = prediction_metrics(labels, probabilities, .5)
            self.check_metrics(row['metrics'], target, 'test', name)
            equal(row['metrics'], metrics, 'prediction_metrics', name)
            bce = number(row['bce'], name, low=0)
            require(math.isclose(bce, math.fsum(losses) / len(losses), rel_tol=BCE_RTOL, abs_tol=BCE_ATOL),
                    'prediction_bce', name, 'BCE differs from stable logits-based recomputation')
            signature = {sid: {k: p[k] for k in ('label', 'logit', 'probability', 'prediction')}
                         for sid, p in by_id.items()}
            cache_key = (run['checkpoint_sha256'], target)
            if cache_key in cached:
                equal(signature, cached[cache_key], 'alias_predictions', name)
            cached[cache_key] = signature
            self.predictions[key] = by_id
        self.evaluation = evaluation

    def reports(self):
        name = self.only('/summary.json')
        summary = self.obj(name)
        base = name.rsplit('/', 1)[0]
        equal(summary['evaluation'], self.evaluation_name[len(self.study) + 1:], 'report_binding', name)
        equal(summary['evaluation_sha256'], sha(self.read(self.evaluation_name)), 'report_binding', name)

        def stats(values):
            valid = [v for v in values if v is not None]
            return {'mean': statistics.mean(valid) if valid else None,
                    'sd': statistics.stdev(valid) if len(valid) > 1 else None,
                    'valid_count': len(valid), 'undefined_count': len(values) - len(valid)}

        expected = {'per_scenario': [], 'gaps': []}
        for scenario in SCENARIOS:
            for configuration in CONFIGURATIONS:
                expected['per_scenario'].append({'scenario': scenario, 'configuration': configuration,
                    'seeds': list(SEEDS), 'metrics': {m: stats([self.evaluations_by_slot[scenario, configuration, seed]['metrics'][m]
                        for seed in SEEDS]) for m in COUNT_METRICS + RATE_METRICS}})
        for gap, left, right in (('delta_fkg', 'E1', 'E2'), ('delta_iium', 'E3', 'E4')):
            for configuration in CONFIGURATIONS:
                values = {}
                for metric in RATE_METRICS:
                    pairs = [(self.evaluations_by_slot[left, configuration, seed]['metrics'][metric],
                              self.evaluations_by_slot[right, configuration, seed]['metrics'][metric]) for seed in SEEDS]
                    values[metric] = stats([None if a is None or b is None else a - b for a, b in pairs])
                expected['gaps'].append({'gap': gap, 'configuration': configuration,
                    'left_scenario': left, 'right_scenario': right, 'seeds': list(SEEDS), 'metrics': values})
        for table, entries in expected.items():
            equal(summary[table], entries, 'report_statistics', name + ':' + table)
            rows = []
            for entry in entries:
                identity = {k: v for k, v in entry.items() if k != 'metrics'}
                identity['seeds'] = ';'.join(map(str, SEEDS))
                rows.extend(dict(identity, metric=m, **s) for m, s in entry['metrics'].items())
            self.compare_csv(base + f'/{table}.csv', rows)
        per_run = []
        for row in self.evaluation['rows']:
            flat = {k: v for k, v in row.items() if k != 'metrics'}
            flat.update({k: v for k, v in row['metrics'].items() if k != 'undefined_reasons'})
            flat['undefined_reasons'] = '; '.join(f'{k}: {v}' for k, v in row['metrics']['undefined_reasons'].items())
            per_run.append(flat)
        self.compare_csv(base + '/per_run.csv', per_run)

    def compare_csv(self, name, expected):
        encoded = [{k: 'NA' if v is None else str(v) for k, v in r.items()} for r in expected]
        # Ordering is not scientific identity; duplicates/missing/extra rows are.
        equal(sorted(map(canonical, self.csv(name))), sorted(map(canonical, encoded)), 'report_csv', name)

    def gradcam(self):
        from PIL import Image
        import numpy as np
        name = self.only('/metadata.csv')
        base = name.rsplit('/', 1)[0]
        cams = self.csv(name)
        equal(self.obj(base + '/provenance.json'), {'configuration_sha256': self.config_sha,
              'development_sha256': self.development_sha, 'examples_sha256': self.config['data']['gradcam_examples_sha256'],
              'visualization_slots': len(cams)}, 'gradcam_provenance', base)
        seed = self.config['gradcam']['training_seed']
        equal(seed, SEEDS[0], 'protocol', name)
        equal(self.config['gradcam']['target_class'], 'ground_truth', 'protocol', name)
        ids = set(r['sample_id'] for r in cams)
        equal(len(ids), self.config['gradcam']['expected_unique_images'], 'gradcam_grid', name)
        if self.examples is not None:
            equal(sorted(ids), sorted(self.examples), 'gradcam_membership', name)
        expected = {(sid, source, c) for sid in ids for source in SOURCES for c in CONFIGURATIONS}
        indexed = self.index(cams, ('sample_id', 'model_source', 'configuration'), expected, name)
        inputs, images = {}, {}
        for (sid, source, configuration), row in indexed.items():
            run = self.runs['final', source, configuration, seed]
            target = row['source']
            scenarios = [s for s, spec in SCENARIOS.items() if spec == {'model_source': source, 'test_source': target}]
            require(len(scenarios) == 1, 'gradcam_identity', sid, 'unknown source pairing')
            predictions = self.predictions[scenarios[0], configuration, seed]
            require(sid in predictions, 'gradcam_membership', sid, 'sample absent from evaluation')
            p = predictions[sid]
            for key, value in {'seed': str(seed), 'label': p['label'], 'target_class': p['label'],
                               'prediction': p['prediction'], 'correct': str(p['prediction'] == p['label']),
                               'checkpoint_sha256': run['checkpoint_sha256'],
                               'alias_of': 'NA' if run['alias_of'] is None else run['alias_of']}.items():
                equal(row[key], value, 'gradcam_prediction_binding', sid + ':' + key)
            probability = number(row['probability'], name, low=0, high=1, text=True)
            difference = abs(probability - float(p['probability']))
            self.cam_comparisons.append({'sample_id': sid, 'model_source': source,
                'configuration': configuration, 'seed': seed,
                'evaluation_probability': float(p['probability']), 'gradcam_probability': probability,
                'absolute_difference': difference})
            if difference > CAM_PROBABILITY_ATOL:
                self.findings.append({'code': 'gradcam_probability', 'location': name,
                    'sample_id': sid, 'model_source': source, 'configuration': configuration,
                    'evaluation_probability': float(p['probability']), 'gradcam_probability': probability,
                    'absolute_difference': difference,
                    'message': 'Same-checkpoint probabilities disagree beyond declared tolerance. '
                    'Different batch sizes are a possible cause, not verified without weights.'})
            equal(row['prediction'], str(int(probability >= .5)), 'gradcam_prediction_binding', sid)
            prefix = f'{sid}_{source}_{configuration}_{seed}'
            equal(row['file_prefix'], prefix, 'gradcam_identity', sid)
            pixels = {}
            for kind in ('input', 'heatmap', 'overlay'):
                image_name = base + f'/{prefix}_{kind}.png'
                raw = self.read(image_name)
                with Image.open(io.BytesIO(raw)) as im:
                    require(im.format == 'PNG' and im.mode == 'RGB'
                            and im.size == tuple(self.config['preprocessing']['output_size']),
                            'gradcam_image', image_name, 'PNG format/dimensions differ from frozen preprocessing')
                    im.load()
                    pixels[kind] = np.asarray(im, dtype=np.float64)
                images[sid, source, configuration, kind] = raw
                if kind == 'input':
                    if sid in inputs:
                        equal(sha(raw), inputs[sid], 'gradcam_input_equality', sid)
                    inputs[sid] = sha(raw)
            alpha = number(self.config['gradcam']['overlay_alpha'], name, low=0, high=1)
            blended = np.rint((1 - alpha) * pixels['input'] + alpha * pixels['heatmap'])
            # Original blending precedes uint8 rounding of all three PNGs. The
            # quantized inputs bound the reconstructed overlay to one byte.
            require(float(np.max(np.abs(blended - pixels['overlay']))) <= 1,
                    'gradcam_rendering', prefix, 'overlay disagrees with frozen alpha blending')
        for sid, source, configuration in indexed:
            if self.runs['final', source, configuration, seed]['alias_of']:
                baseline = indexed[sid, source, 'baseline']
                equal({k: v for k, v in indexed[sid, source, configuration].items()
                       if k not in ('configuration', 'alias_of', 'file_prefix')},
                      {k: v for k, v in baseline.items() if k not in ('configuration', 'alias_of', 'file_prefix')},
                      'gradcam_alias_metadata', sid)
                for kind in ('input', 'heatmap', 'overlay'):
                    equal(sha(images[sid, source, configuration, kind]), sha(images[sid, source, 'baseline', kind]),
                          'gradcam_alias_image', sid + ':' + kind)
        self.cams = cams

    def run(self):
        for name, data in self.files.items():
            safe_path(name)
            require(isinstance(data, bytes), 'member_type', name, 'in-memory members must be bytes')
        for stage in (self.identity, self.runs_and_selections, self.manifests,
                      self.evaluations, self.reports, self.gradcam):
            try:
                stage()
            except AuditError:
                raise
            except (KeyError, TypeError, ValueError, IndexError, OverflowError, RecursionError,
                    OSError, UnicodeError, csv.Error, yaml.YAMLError) as exc:
                raise AuditError('invalid_record', self.location, f'{stage.__name__}: {exc}') from exc
        aliases = sum(r['alias_of'] is not None for r in self.runs.values())
        return {'status': 'passed_with_warnings' if self.findings else 'passed', 'warnings': self.findings,
                'archive_files': len(self.files), 'evaluations': len(self.evaluation['rows']),
                'search_runs': 8, 'unique_final_runs': 12 - aliases, 'final_aliases': aliases,
                'selected': {s: r['candidate'] for s, r in self.selections.items()},
                'gradcam_slots': len(self.cams), 'gradcam_images': len({r['sample_id'] for r in self.cams}),
                'configuration_sha256': self.config_sha, 'source_bytes_verified': self.source_verified,
                'frozen_test_membership_verified': self.split is not None,
                'gradcam_probability_agreement_verified': not self.findings,
                'gradcam_probability_comparison': {
                    'compared_slots': len(self.cams), 'class_and_checkpoint_agreements': len(self.cams),
                    'slots_above_tolerance': len(self.findings),
                    'max_absolute_difference': max((f['absolute_difference'] for f in self.cam_comparisons), default=0.0),
                    'maximum_slots': [f for f in self.cam_comparisons
                        if f['absolute_difference'] == max((c['absolute_difference'] for c in self.cam_comparisons), default=0.0)]},
                'checkpoint_verification': {'unique_references': len(self.checkpoints),
                    'present_files_verified': self.present_checkpoints,
                    'missing_files': sorted(n for n in self.checkpoints if n not in self.files), 'weights_loaded': False},
                'numerical_tolerances': {'sigmoid_absolute': PROBABILITY_ATOL,
                    'bce_absolute': BCE_ATOL, 'bce_relative': BCE_RTOL,
                    'gradcam_probability_absolute': CAM_PROBABILITY_ATOL},
                'checks': 'Exact grids, canonical config/source identity, history replay, selection/result hashes, '
                    'registry, aliases, eval/final binding, available manifests, independent confusion/AUC, '
                    'CSV logits/probabilities/BCE, paired statistics, Grad-CAM provenance/classes/rendering/alias images passed. '
                    'Grad-CAM cross-batch probability differences are reported separately as warnings, without a causal claim.',
                'limitations': self.limitations}


def audit_members(files, *, repo_root=ROOT):
    """Audit canonical path -> bytes mapping; no writes/network/experiment imports.

    repo_root=None disables local source/manifest lookups and reports unavailable
    checks. Present but incorrect frozen inputs fail rather than being skipped.
    Cross-batch Grad-CAM score differences return passed_with_warnings
    with individual findings, so all rendering/alias checks still run.
    """
    return _Audit(files, repo_root).run()


def audit_archive(archive=ARCHIVE, *, repo_root=ROOT):
    files, archive_sha = read_archive(archive)
    return dict(archive_sha256=archive_sha, **audit_members(files, repo_root=repo_root))


def export_assets(files, dest, audit):
    """Historical documentation output, explicitly separate from verification."""
    from PIL import Image, ImageDraw
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name in files:
        if not name.endswith('/result.json'):
            continue
        run = parse_json(files[name], name)
        if run['alias_of'] is None:
            history_name = name.rsplit('/', 1)[0] + '/' + run['checkpoint'].split('/')[-2] + '/history.jsonl'
            history = [parse_json(line, history_name) for line in files[history_name].splitlines()]
            curve(dest / f"{run['kind']}_{run['source']}_{run['configuration']}_{run['seed']}.svg", history, run)
    for suffix in ('/per_scenario.csv', '/per_run.csv', '/gaps.csv'):
        name = next(n for n in files if n.endswith(suffix))
        (dest / suffix[1:]).write_bytes(files[name])
    name = next(n for n in files if n.endswith('/metadata.csv'))
    cams = parse_csv(files[name], name)
    for sid in dict.fromkeys(r['sample_id'] for r in cams):
        sheet = Image.new('RGB', (1000, 320), 'white')
        draw = ImageDraw.Draw(sheet)
        for j, (source, configuration) in enumerate((s, c) for s in SOURCES for c in CONFIGURATIONS):
            row = next(r for r in cams if r['sample_id'] == sid and r['model_source'] == source and r['configuration'] == configuration)
            image_name = name.rsplit('/', 1)[0] + '/' + row['file_prefix'] + '_overlay.png'
            with Image.open(io.BytesIO(files[image_name])) as original:
                im = original.convert('RGB')
                im.thumbnail((245, 270))
                sheet.paste(im, (j * 250, 45))
            draw.text((j * 250 + 2, 3), f'{source} / {configuration}', fill='black')
            draw.text((j * 250 + 2, 18), f"label={row['label']}; pred={row['prediction']}; p={float(row['probability']):.3f}", fill='black')
        safe_path(sid)
        sheet.save(dest / f'gradcam_pair_{sid}.jpg', quality=88)
    (dest / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')


def curve(path, history, run):
    # Two panels, epoch BCE and validation BA; no test-derived fitting.
    title = f"{run['kind']} / {run['source']} / {run['configuration']} / seed {run['seed']}"
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="360" viewBox="0 0 1000 360"><rect width="1000" height="360" fill="white"/><text x="30" y="25" font-size="17">{escape(title)}</text>']
    panels = [('BCE', [('train_bce', '#1565c0'), ('val_bce', '#d84315')]),
              ('Validation balanced accuracy', [('balanced_accuracy', '#2e7d32')])]
    for pi, (label, series) in enumerate(panels):
        x0, y0, w, h = 55 + pi * 500, 60, 420, 230
        maximum = max(r[k] for r in history for k, c in series) * 1.08 if pi == 0 else 1
        maximum = max(maximum, .01)
        parts.append(f'<text x="{x0}" y="48">{label}</text>')
        for tick in range(6):
            value, y = maximum * tick / 5, y0 + h - h * tick / 5
            parts.append(f'<path d="M{x0} {y}h{w}" stroke="#ddd"/><text x="{x0-45}" y="{y+4}" font-size="11">{value:.2f}</text>')
        for si, (key, color) in enumerate(series):
            values = [r[key] if pi == 0 else r['val_metrics'][key] for r in history]
            pts = ' '.join(f'{x0+i*w/max(1,len(values)-1):.2f},{y0+h-v/maximum*h:.2f}' for i, v in enumerate(values))
            parts.append(f'<polyline points="{pts}" stroke="{color}" fill="none" stroke-width="2"/><text x="{x0+si*150}" y="335" fill="{color}" font-size="12">{key}</text>')
        parts.append(f'<text x="{x0}" y="310" font-size="12">epoch 1 → {len(history)}; checkpoint epoch {run["best_epoch"]}</text>')
    path.write_text(''.join(parts) + '</svg>\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    parser.add_argument('--repo-root', type=Path, default=ROOT)
    parser.add_argument('--output-dir', type=Path, default=DESTINATION)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    try:
        files, archive_sha = read_archive(args.archive)
        audit = dict(archive_sha256=archive_sha, **audit_members(files, repo_root=args.repo_root))
        if not args.check_only:
            export_assets(files, args.output_dir, audit)
    except AuditError as exc:
        print(json.dumps({'error': exc.to_dict()}, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
