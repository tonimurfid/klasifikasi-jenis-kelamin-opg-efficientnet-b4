"""Independently recalculate every Excel formula in the synthetic workbook.

Install optional audit dependencies in an isolated environment:
    pip install formulas openpyxl
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import formulas
import openpyxl


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKBOOK = (ROOT / "docs/project/assets/manualisasi_mbconv_20260929"
                    / "manualisasi_efficientnet_b4_rumus_lengkap.xlsx")
ADDRESS = re.compile(r"^'\[[^]]+\]([^']+)'!([A-Z]+[0-9]+)$")


def audit(path: Path) -> dict:
    # Random access to a read-only worksheet reparses XML for every cell.
    cached = openpyxl.load_workbook(path, data_only=True)
    formula_book = openpyxl.load_workbook(path, data_only=False)
    sheet_names = {sheet.title.upper(): sheet.title for sheet in cached}
    formulas_by_address = {
        (sheet.title.upper(), cell.coordinate): cell
        for sheet in formula_book
        for row in sheet
        for cell in row
        if cell.data_type == "f"
    }
    calculated = formulas.ExcelModel().loads(str(path)).finish().calculate()
    checked = set()
    greatest_error = 0.0
    for address, result in calculated.items():
        match = ADDRESS.fullmatch(address)
        if not match:
            continue
        sheet_name, coordinate = match.groups()
        key = (sheet_name, coordinate)
        if key not in formulas_by_address:
            continue
        actual = result.value.item()
        expected = cached[sheet_names[sheet_name]][coordinate].value
        if isinstance(expected, (int, float)) and not isinstance(expected, bool):
            if not isinstance(actual, (int, float)) or not math.isfinite(actual):
                raise AssertionError((key, actual, expected))
            error = abs(float(actual) - float(expected))
            greatest_error = max(greatest_error, error)
            if error > 1e-9 + 1e-9 * abs(float(expected)):
                raise AssertionError((key, actual, expected, error))
        elif actual != expected:
            raise AssertionError((key, actual, expected))
        checked.add(key)
    missing = set(formulas_by_address) - checked
    if missing:
        raise AssertionError(f"Missing recalculated formulas: {sorted(missing)[:10]}")
    check_rows = [row for row in range(5, cached["Check"].max_row + 1)
                  if cached["Check"][f"A{row}"].value is not None]
    if not check_rows or any(cached["Check"][f"E{row}"].value != "OK"
                             for row in check_rows):
        raise AssertionError("One or more cross-check rows did not pass")
    return {"status": "PASS", "workbook": str(path),
            "formula_cells_checked": len(checked),
            "maximum_absolute_cache_difference": greatest_error,
            "crosscheck_rows": len(check_rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", type=Path, default=DEFAULT_WORKBOOK)
    print(json.dumps(audit(parser.parse_args().workbook), indent=2))
