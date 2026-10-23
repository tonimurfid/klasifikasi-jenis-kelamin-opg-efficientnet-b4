"""Descriptive seed summaries and paired domain gaps; no significance tests."""

from __future__ import annotations

from collections.abc import Mapping
import math
from numbers import Real
from statistics import mean, stdev

from .metrics import COUNT_METRICS, RATE_METRICS


_SCENARIOS = ("E1", "E2", "E3", "E4")
_CONFIGURATIONS = ("baseline", "selected")
_GAPS = (("delta_fkg", "E1", "E2"), ("delta_iium", "E3", "E4"))


def _validate_metrics(metrics) -> None:
    expected = set(COUNT_METRICS + RATE_METRICS) | {"undefined_reasons"}
    if not isinstance(metrics, Mapping) or set(metrics) != expected:
        raise ValueError("metrics must contain exactly the binary_metrics keys")
    for name in COUNT_METRICS:
        if type(metrics[name]) is not int or metrics[name] < 0:
            raise ValueError(f"metrics.{name} must be a nonnegative integer")
    if (metrics["n"] == 0
            or metrics["n"] != sum(metrics[name] for name in ("tp", "fp", "fn", "tn"))
            or metrics["female_support"] != metrics["tn"] + metrics["fp"]
            or metrics["male_support"] != metrics["tp"] + metrics["fn"]):
        raise ValueError("metrics counts/supports must be consistent and nonempty")
    undefined = set()
    for name in RATE_METRICS:
        value = metrics[name]
        if value is None:
            undefined.add(name)
        elif (isinstance(value, bool) or not isinstance(value, Real)
              or not 0 <= value <= 1 or not math.isfinite(value)):
            raise ValueError(f"metrics.{name} must be None or a finite rate in [0, 1]")
    reasons = metrics["undefined_reasons"]
    if (not isinstance(reasons, Mapping) or set(reasons) != undefined
            or any(not isinstance(reason, str) or not reason.strip()
                   for reason in reasons.values())):
        raise ValueError("undefined_reasons must explain exactly the None metrics")


def _summary(values) -> dict:
    values = list(values)
    valid = [value for value in values if value is not None]
    return {"mean": mean(valid) if valid else None,
            "sd": stdev(valid) if len(valid) > 1 else None,
            "valid_count": len(valid), "undefined_count": len(values) - len(valid)}


def aggregate_results(rows, expected_seeds=(1103, 2207, 3301)) -> dict:
    """Require the complete E1--E4 x baseline/selected x expected-seed grid.

    The default grid has 24 slots. Alternate nonempty, unique integer seed
    sequences support small synthetic checks. Every invalid/missing/duplicate
    slot raises ValueError; ordering does not affect the output.

    Return ``{"per_scenario": [...], "gaps": [...]}``. Each scenario entry
    identifies scenario/configuration/seeds and has a ``metrics`` mapping for
    all counts and rates. Each metric summary has ``mean``, ``sd`` (sample,
    ddof=1), ``valid_count`` and ``undefined_count``. Counts are seed-wise
    descriptive summaries, not pooled confusion matrices. None is retained
    when no values exist, and SD is None with fewer than two valid values.

    Gap entries identify ``gap`` (delta_fkg or delta_iium), configuration,
    left/right scenarios and seeds, plus the same summaries for rates only.
    Each rate is subtracted within seed BEFORE aggregation. If either side
    is undefined, that pair is undefined. Count gaps are omitted because the
    test domains have different supports. Gaps are fractions, not percentage
    points. No inferential significance or configuration ranking is claimed.
    Inputs, including nested metrics/reasons dictionaries, are never mutated.
    """
    try:
        seeds = tuple(expected_seeds)
    except TypeError as exc:
        raise ValueError("expected_seeds must be a nonempty iterable of unique integers") from exc
    if (not seeds or any(type(seed) is not int for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("expected_seeds must be a nonempty iterable of unique integers")
    seeds = tuple(sorted(seeds))
    expected = {(scenario, configuration, seed)
                for scenario in _SCENARIOS for configuration in _CONFIGURATIONS
                for seed in seeds}
    try:
        iterator = iter(rows)
    except TypeError as exc:
        raise ValueError("rows must be an iterable of result mappings") from exc
    indexed = {}
    for row in iterator:
        if not isinstance(row, Mapping) or not {"scenario", "configuration", "seed", "metrics"} <= set(row):
            raise ValueError("Each row requires scenario, configuration, seed and metrics")
        scenario, configuration, seed = row["scenario"], row["configuration"], row["seed"]
        if not isinstance(scenario, str) or scenario not in _SCENARIOS:
            raise ValueError(f"Unknown scenario: {scenario!r}")
        if not isinstance(configuration, str) or configuration not in _CONFIGURATIONS:
            raise ValueError(f"Unknown configuration: {configuration!r}")
        if type(seed) is not int or seed not in seeds:
            raise ValueError(f"Unexpected seed: {seed!r}")
        key = (scenario, configuration, seed)
        if key in indexed:
            raise ValueError(f"Duplicate result slot: {key!r}")
        _validate_metrics(row["metrics"])
        indexed[key] = row["metrics"]
    missing = expected - indexed.keys()
    if missing:
        raise ValueError(f"Incomplete result grid: missing {len(missing)} slots: {sorted(missing)!r}")

    per_scenario = []
    for scenario in _SCENARIOS:
        for configuration in _CONFIGURATIONS:
            summaries = {metric: _summary(indexed[scenario, configuration, seed][metric]
                                          for seed in seeds)
                         for metric in COUNT_METRICS + RATE_METRICS}
            per_scenario.append({"scenario": scenario, "configuration": configuration,
                                 "seeds": list(seeds), "metrics": summaries})
    gaps = []
    for gap, left, right in _GAPS:
        for configuration in _CONFIGURATIONS:
            summaries = {}
            for metric in RATE_METRICS:
                paired = []
                for seed in seeds:
                    a, b = indexed[left, configuration, seed][metric], indexed[right, configuration, seed][metric]
                    paired.append(None if a is None or b is None else a - b)
                summaries[metric] = _summary(paired)
            gaps.append({"gap": gap, "configuration": configuration,
                         "left_scenario": left, "right_scenario": right,
                         "seeds": list(seeds), "metrics": summaries})
    return {"per_scenario": per_scenario, "gaps": gaps}
