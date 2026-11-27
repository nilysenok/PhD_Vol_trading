"""Рисунки главы 3 (Р2-FIG): в генераторе нет вписанных руками чисел данных. Сканер AST + мутанты (подложенные числа)."""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

FIG = Path(__file__).resolve().parents[1] / "models_v2/gl3v/fig"
ALLOWED_INT = {0, 1, 2, 3, 4, 5, 8, 12, 22, 2017, 2026}  # индексы, горизонты, границы периода, размеры PNG-блоков, длина sha
DECIMAL_IN_TEXT = re.compile(r"\d[.,]\d{2,}")  # «0,305», «0.3052» в строке — число результата, вписанное текстом


def _nums(node) -> list:
    return [e for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, (int, float)) and not isinstance(e.value, bool)]


def scan(src: str, plot: bool) -> list:
    """Нарушения: модуль данных — никаких float и int вне ALLOWED_INT; модуль оформления (plot) — float с тремя и более
    десятичными знаками и коллекции из четырёх и более чисел; везде — десятичные числа в строках."""
    bad = []
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and DECIMAL_IN_TEXT.search(n.value):
            bad.append(f"строка с числом: {n.value[:40]!r}")
        if isinstance(n, ast.Constant) and isinstance(n.value, float) and not isinstance(n.value, bool):
            dec = repr(n.value).split(".")[1].rstrip("0") if "." in repr(n.value) else ""
            if not plot or len(dec) >= 3:
                bad.append(f"float {n.value!r}, строка {n.lineno}")
        if not plot and isinstance(n, ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool) \
                and n.value not in ALLOWED_INT:
            bad.append(f"int {n.value!r}, строка {n.lineno}")
        if isinstance(n, (ast.List, ast.Tuple, ast.Set)) and len(_nums(n)) >= 4:
            bad.append(f"коллекция из {len(_nums(n))} чисел, строка {n.lineno}")
    return bad


def _files():
    return sorted(FIG.glob("*.py"))


@pytest.mark.parametrize("path", _files(), ids=lambda p: p.name)
def test_generator_has_no_typed_numbers(path):
    assert scan(path.read_text(encoding="utf-8"), plot=path.name == "plot.py") == []


def test_all_modules_are_scanned_and_small():
    names = {p.name for p in _files()}
    assert {"spec.py", "tables.py", "data.py", "render.py", "plot.py", "build.py"} <= names
    for p in _files():
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 200, p.name


@pytest.mark.parametrize("src,plot", [
    ("x = 0.305\n", False),  # печатное число в модуле данных
    ("x = 0.3052\n", True),  # число с четырьмя знаками в оформлении
    ("v = [0.3, 0.4, 0.5, 0.6]\n", True),  # список из четырёх чисел
    ("v = (1, 5, 22, 7)\n", False),  # кортеж из четырёх чисел
    ("x = 305\n", False),  # целое вне списка
    ("t = 'HAR-J 0,305'\n", True),  # число текстом
    ("t = 'QLIKE 0.4243'\n", False),
])
def test_scanner_catches_mutants(src, plot):
    assert scan(src, plot) != []


def test_scanner_passes_honest_snippets():
    assert scan("HS = (1, 5, 22)\nY = tuple(range(2017, 2026))\nt = 'годы 2017–2025'\n", plot=False) == []
    assert scan("ax.bar(x, v, width=0.5, alpha=0.85)\nfigsize=(10, 7.5)\n", plot=True) == []
