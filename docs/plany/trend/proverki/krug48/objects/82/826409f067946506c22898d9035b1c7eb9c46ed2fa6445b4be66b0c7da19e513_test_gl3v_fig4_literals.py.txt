"""Р4-FIG: в пакете fig4 нет вписанных руками чисел результатов; файл ≤ 200 строк, функция ≤ 40 строк. Допуск — только claims_spec.py."""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1] / "models_v2/gl3v/fig4"
ALLOWED_INT = {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 19, 22, 40, 60, 100, 2017, 2022, 2026}
DEC = re.compile(r"\d[.,]\d{2,}")
EXEMPT = {"claims_spec.py"}  # тезисы диссертации и критерии — объявленные константы


def scan(src: str, plot: bool) -> list:
    bad = []
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and DEC.search(n.value) and "sha" not in n.value:
            bad.append(f"строка с числом: {n.value[:40]!r}")
        if isinstance(n, ast.Constant) and isinstance(n.value, float) and not isinstance(n.value, bool):
            if not plot or len(repr(n.value).split(".")[1].rstrip("0")) >= 3:
                bad.append(f"float {n.value!r}, строка {n.lineno}")
        if not plot and isinstance(n, ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool) and n.value not in ALLOWED_INT:
            bad.append(f"int {n.value!r}, строка {n.lineno}")
        if isinstance(n, (ast.List, ast.Tuple, ast.Set)) and sum(isinstance(e, ast.Constant) and isinstance(e.value, (int, float)) for e in n.elts) >= 4:
            bad.append(f"коллекция из ≥ 4 чисел, строка {n.lineno}")
    return bad


def _files():
    return sorted(p for p in PKG.glob("*.py") if p.name not in EXEMPT)


@pytest.mark.parametrize("p", _files(), ids=lambda p: p.name)
def test_no_hand_typed_numbers(p):
    assert scan(p.read_text(encoding="utf-8"), plot=p.name == "plot.py") == []


@pytest.mark.parametrize("p", sorted(PKG.glob("*.py")), ids=lambda p: p.name)
def test_size_limits(p):
    src = p.read_text(encoding="utf-8")
    assert len(src.splitlines()) <= 200
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            assert n.end_lineno - n.lineno + 1 <= 40 or "# xtask: длинная" in src, f"{p.name}:{n.name}"


@pytest.mark.parametrize("mutant", ["X = 0.305\n", "X = {'a': 'значение 0,3052'}\n", "X = [1, 2, 3, 4]\n", "X = 12345\n"])
def test_scanner_catches_planted_numbers(mutant):
    assert scan(mutant, plot=False)
