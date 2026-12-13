"""Р4-PRES: числа слайдов — только из ячеек-источников; «число вписано в генератор» ловится; пределы размера файлов."""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from models_v2.gl3v.pres import build, claims
from models_v2.gl3v.pres.src import Src

PKG = Path(build.__file__).parent
DEC = re.compile(r"\d+,\d+")


@pytest.fixture(scope="module")
def rendered():
    return build.render_all(Src())


def test_generator_code_has_no_typed_numbers():
    assert claims.scan_dir(PKG) == {}


def test_scanner_catches_typed_number_in_text_template():
    src = (PKG / "s_text.py").read_text(encoding="utf-8")
    assert claims.scan_numbers(src) == []
    typed = src.replace("{caveat(src, h)}", "0,3689", 1)  # подстановка из источника заменена набранным числом
    assert typed != src and claims.scan_numbers(typed)


@pytest.mark.parametrize("code", ['x = "0,3689"', "x = 0.3689", 'x = f"{a}, 12 %"', 'x = "QLIKE 0.61"'])
def test_scanner_catches_variants(code):
    assert claims.scan_numbers(code)


@pytest.mark.parametrize("code", ['x = "3.6"', "x = 22", 'x = f"{a:.4f}"', 'x = "(47)"'])
def test_scanner_allows_ids_and_ints(code):
    assert claims.scan_numbers(code) == []


def _sections(text: str) -> tuple[str, str]:
    prop = text.split("## Предлагаемая формулировка")[1].split("## Оговорки")[0]
    nums = text.split("## Новые числа")[1].split("## Предлагаемая формулировка")[0]
    return prop, nums


def test_every_decimal_in_proposal_is_a_cell_or_table_value(rendered):
    """Десятичное число в формулировке обязано стоять в таблице ячеек или таблицах слайда (иначе оно взято не из источника)."""
    for name, text in rendered.items():
        if not name.startswith("SLAJD_"):
            continue
        prop, nums = _sections(text)
        for tok in set(DEC.findall(prop)):
            assert tok in nums, f"{name}: число {tok} формулировки не найдено в ячейках-источниках"


def test_decimal_substituted_in_proposal_is_not_in_cells(rendered):
    prop, nums = _sections(rendered["SLAJD_3.md"])
    tok = DEC.findall(prop)[0]
    fake = tok[:-1] + ("1" if tok[-1] != "1" else "2")
    assert fake not in nums


def test_size_limits():
    for p in sorted(PKG.glob("*.py")):
        text = p.read_text(encoding="utf-8")
        assert len(text.splitlines()) <= 200, p.name
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.FunctionDef):
                assert node.end_lineno - node.lineno + 1 <= 40, f"{p.name}:{node.name}"
