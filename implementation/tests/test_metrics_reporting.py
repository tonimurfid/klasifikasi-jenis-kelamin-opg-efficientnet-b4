"""Synthetic, CPU-only checks for binary metrics and descriptive reporting."""

import copy
import json
import math
import random
import unittest
from statistics import stdev

from opg.metrics import COUNT_METRICS, RATE_METRICS, binary_metrics
from opg.reporting import aggregate_results


def accuracy_metrics(correct):
    labels = [0] * 5 + [1] * 5
    scores = [label if index < correct else 1 - label
              for index, label in enumerate(labels)]
    return binary_metrics(labels, scores)


def grid(seeds=(1103, 2207, 3301)):
    return [{"scenario": scenario, "configuration": configuration, "seed": seed,
             "metrics": accuracy_metrics(8)}
            for scenario in ("E1", "E2", "E3", "E4")
            for configuration in ("baseline", "selected") for seed in seeds]


class BinaryMetricsTests(unittest.TestCase):
    def test_manual_confusion_matrix_and_auc(self):
        labels = [0, 0, 0, 1, 0, 0, 0, 1, 1, 1]
        scores = [.05, .1, .2, .3, .4, .6, .7, .8, .9, 1.]
        result = binary_metrics(labels, scores)
        self.assertEqual(set(result), set(COUNT_METRICS + RATE_METRICS) | {"undefined_reasons"})
        for key, value in {"tp": 3, "fn": 1, "fp": 2, "tn": 4, "n": 10,
                           "female_support": 6, "male_support": 4}.items():
            self.assertEqual(result[key], value)
        for key, value in {"accuracy": .7, "balanced_accuracy": 17 / 24,
                           "precision": .6, "sensitivity": .75, "specificity": 2 / 3,
                           "f1": 2 / 3, "auc_roc": .875}.items():
            self.assertAlmostEqual(result[key], value)
        self.assertEqual(result["undefined_reasons"], {})

    def test_boundary_threshold_and_raw_score_auc(self):
        scores = [0., .5, 1.]
        labels = [0, 1, 1]
        self.assertEqual(binary_metrics(labels, scores)["tp"], 2)
        self.assertEqual(binary_metrics(labels, scores, 0)["fp"], 1)
        self.assertEqual(binary_metrics(labels, scores, 1)["fn"], 1)
        for threshold in (0, .5, 1):
            self.assertEqual(binary_metrics(labels, scores, threshold)["auc_roc"], 1.)

    def test_ties_get_half_credit(self):
        self.assertEqual(binary_metrics([0, 1, 0, 1], [.5] * 4)["auc_roc"], .5)
        self.assertEqual(binary_metrics([0, 1, 0, 1], [.1, .1, .8, .9])["auc_roc"], .625)
        self.assertEqual(binary_metrics([0, 1], [1., 0.])["auc_roc"], 0.)

    def test_rank_auc_matches_pairwise_oracle_with_many_ties(self):
        rng = random.Random(1103)
        for size in range(2, 65):
            labels = [0, 1] + [rng.randrange(2) for _ in range(size - 2)]
            scores = [rng.randrange(5) / 4 for _ in range(size)]
            positive = [score for label, score in zip(labels, scores) if label == 1]
            negative = [score for label, score in zip(labels, scores) if label == 0]
            expected = sum(1 if a > b else .5 if a == b else 0
                           for a in positive for b in negative) / (len(positive) * len(negative))
            self.assertAlmostEqual(binary_metrics(labels, scores)["auc_roc"], expected)

    def test_no_predicted_positives_f1_is_legitimate_zero(self):
        result = binary_metrics([0, 1], [.1, .2])
        self.assertIsNone(result["precision"])
        self.assertEqual(result["sensitivity"], 0.)
        self.assertEqual(result["f1"], 0.)
        self.assertNotIn("f1", result["undefined_reasons"])

    def test_all_negative_no_predictions_f1_denominator_zero(self):
        result = binary_metrics([0, 0], [.1, .2])
        for key in ("precision", "sensitivity", "f1", "balanced_accuracy", "auc_roc"):
            self.assertIsNone(result[key])
            self.assertTrue(result["undefined_reasons"][key])
        self.assertEqual(result["accuracy"], 1.)
        self.assertEqual(result["specificity"], 1.)
        self.assertEqual(set(result["undefined_reasons"]),
                         {key for key in RATE_METRICS if result[key] is None})

    def test_single_class_with_errors_keeps_defined_zero_f1(self):
        female_only = binary_metrics([0, 0], [.9, .9])
        self.assertEqual(female_only["precision"], 0.)
        self.assertEqual(female_only["f1"], 0.)
        self.assertIsNone(female_only["sensitivity"])
        male_only = binary_metrics([1, 1], [.1, .1])
        self.assertEqual(male_only["f1"], 0.)
        self.assertIsNone(male_only["specificity"])
        self.assertIsNone(male_only["balanced_accuracy"])
        self.assertIsNone(male_only["auc_roc"])

    def test_generators_numeric_float_labels_and_no_mutation(self):
        labels, scores = [0., 1.], [.1, .9]
        before = copy.deepcopy((labels, scores))
        expected = binary_metrics(labels, scores)
        self.assertEqual((labels, scores), before)
        self.assertEqual(binary_metrics(iter(labels), iter(scores)), expected)
        json.dumps(expected, allow_nan=False)

    def test_reject_invalid_inputs(self):
        invalid = [([], []), ([0], []), ([0], [.2, .8]), (None, [.2]),
                   ([0], None), ([2], [.2]), ([-1], [.2]), ([.5], [.2]),
                   ([True], [.2]), ([False], [.2]), (["1"], [.2]),
                   ([None], [.2]), ([float("nan")], [.2]),
                   ([float("inf")], [.2])]
        invalid += [([0], [score]) for score in (
            -.01, 1.01, float("nan"), float("inf"), -float("inf"),
            True, False, None, "0.5", 1j, 10 ** 400)]
        for labels, scores in invalid:
            with self.subTest(labels=labels, scores=scores), self.assertRaises(ValueError):
                binary_metrics(labels, scores)
        for threshold in (-.1, 1.1, True, False, None, "0.5", float("nan"), float("inf")):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                binary_metrics([0, 1], [.1, .9], threshold)


class ReportingTests(unittest.TestCase):
    def test_complete_default_grid_counts_rates_and_json(self):
        rows = grid()
        before = copy.deepcopy(rows)
        report = aggregate_results(rows)
        self.assertEqual(rows, before)
        self.assertEqual(set(report), {"per_scenario", "gaps"})
        self.assertEqual(len(report["per_scenario"]), 8)
        self.assertEqual(len(report["gaps"]), 4)
        for entry in report["per_scenario"]:
            self.assertEqual(entry["seeds"], [1103, 2207, 3301])
            self.assertEqual(set(entry["metrics"]), set(COUNT_METRICS + RATE_METRICS))
            self.assertEqual(entry["metrics"]["accuracy"],
                             {"mean": .8, "sd": 0., "valid_count": 3, "undefined_count": 0})
            self.assertEqual(entry["metrics"]["n"]["mean"], 10)
        for entry in report["gaps"]:
            self.assertEqual(set(entry["metrics"]), set(RATE_METRICS))
            self.assertEqual(entry["metrics"]["accuracy"]["mean"], 0.)
        self.assertEqual(aggregate_results(reversed(rows)), report)
        json.dumps(report, allow_nan=False)

    def test_paired_gap_sample_sd_is_not_difference_of_sds(self):
        rows = grid((11, 22))
        for row in rows:
            if row["scenario"] == "E1":
                row["metrics"] = accuracy_metrics(9 if row["seed"] == 11 else 1)
            elif row["scenario"] == "E2":
                row["metrics"] = accuracy_metrics(2 if row["seed"] == 11 else 8)
            elif row["scenario"] == "E3":
                row["metrics"] = accuracy_metrics(10)
            else:
                row["metrics"] = accuracy_metrics(5)
        report = aggregate_results(rows, expected_seeds=(22, 11))
        for entry in report["gaps"]:
            value = entry["metrics"]["accuracy"]
            if entry["gap"] == "delta_fkg":
                self.assertAlmostEqual(value["mean"], 0.)
                self.assertAlmostEqual(value["sd"], stdev([.7, -.7]))
                self.assertNotAlmostEqual(value["sd"], stdev([.9, .1]) - stdev([.2, .8]))
            else:
                self.assertEqual(value["mean"], .5)
                self.assertEqual(value["sd"], 0.)
            self.assertEqual(value["valid_count"], 2)
        scenario = report["per_scenario"][0]["metrics"]["accuracy"]
        self.assertAlmostEqual(scenario["sd"], .8 / math.sqrt(2))

    def test_na_is_not_zero_and_pairs_only_use_both_defined(self):
        rows = grid((11, 22, 33))
        for row in rows:
            if ((row["scenario"] == "E1" and row["seed"] != 33)
                    or (row["scenario"] == "E2" and row["seed"] != 11)
                    or row["scenario"] == "E3"):
                row["metrics"] = binary_metrics([0, 0], [.1, .2])
        report = aggregate_results(rows, expected_seeds=(11, 22, 33))
        e1 = report["per_scenario"][0]["metrics"]["auc_roc"]
        self.assertEqual(e1["valid_count"], 1)
        self.assertEqual(e1["undefined_count"], 2)
        self.assertIsNotNone(e1["mean"])
        self.assertIsNone(e1["sd"])
        for entry in report["gaps"]:
            # E1 and E2 each have a valid seed, but never the same seed.
            self.assertEqual(entry["metrics"]["auc_roc"],
                             {"mean": None, "sd": None, "valid_count": 0, "undefined_count": 3})
        e3 = next(entry for entry in report["per_scenario"] if entry["scenario"] == "E3")
        self.assertEqual(e3["metrics"]["f1"]["undefined_count"], 3)
        json.dumps(report, allow_nan=False)

    def test_one_seed_sample_sd_is_undefined(self):
        report = aggregate_results(grid((7,)), expected_seeds=(7,))
        self.assertIsNone(report["per_scenario"][0]["metrics"]["accuracy"]["sd"])
        self.assertIsNone(report["gaps"][0]["metrics"]["accuracy"]["sd"])

    def test_gap_keeps_one_valid_pair_without_imputation(self):
        rows = grid((11, 22))
        for row in rows:
            if row["scenario"] == "E1" and row["seed"] == 11:
                row["metrics"] = binary_metrics([0], [.1])
            elif row["scenario"] == "E1":
                row["metrics"] = binary_metrics([0, 1], [.1, .9])
            elif row["scenario"] == "E2":
                row["metrics"] = binary_metrics([0, 1], [.9, .1])
        report = aggregate_results(rows, expected_seeds=(11, 22))
        for entry in report["gaps"]:
            if entry["gap"] == "delta_fkg":
                self.assertEqual(entry["metrics"]["auc_roc"],
                                 {"mean": 1., "sd": None, "valid_count": 1, "undefined_count": 1})

    def test_reject_duplicate_and_incomplete_grid(self):
        rows = grid()
        for invalid in (rows + [copy.deepcopy(rows[0])], rows[:-1] + [rows[0]]):
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                aggregate_results(invalid)
        for invalid in ([], rows[:-1], grid((1103, 2207))):
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                aggregate_results(invalid)

    def test_reject_unknown_labels_seeds_and_malformed_rows(self):
        for key, value in (("scenario", "E5"), ("scenario", []),
                           ("configuration", "tuned"), ("configuration", 1),
                           ("seed", 999), ("seed", True), ("seed", 1103.0)):
            rows = grid()
            rows[0][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                aggregate_results(rows)
        for invalid in (None, [None], [{}]):
            with self.assertRaises(ValueError):
                aggregate_results(invalid)

    def test_reject_bad_expected_seeds(self):
        for seeds in (None, (), (11, 11), (True, 22), (11., 22), ([11], 22), "11"):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                aggregate_results([], expected_seeds=seeds)

    def test_reject_malformed_metric_payloads(self):
        metrics = accuracy_metrics(8)
        bad_metrics = [None, {}, {**metrics, "extra": 0}]
        for key, value in (("n", 0), ("n", True), ("tp", -1), ("tn", 1.5),
                           ("female_support", 999), ("accuracy", float("nan")),
                           ("accuracy", float("inf")), ("precision", True),
                           ("f1", 2.), ("accuracy", 10 ** 400),
                           ("auc_roc", None), ("undefined_reasons", {"f1": "bad"})):
            bad_metrics.append({**metrics, key: value})
        undefined = binary_metrics([0], [.1])
        bad_metrics.append({**undefined, "undefined_reasons":
                            {**undefined["undefined_reasons"], "f1": ""}})
        for payload in bad_metrics:
            rows = grid()
            rows[0]["metrics"] = payload
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                aggregate_results(rows)


if __name__ == "__main__":
    unittest.main()
