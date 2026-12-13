"""Р4-PRES, слайд 24: состав — архивные 17 по п. 6 блока; расхождение с исходным слайдом показано, не исправлено молча."""
from __future__ import annotations

import pytest

from models_v2.gl3v.pres import build, sostav
from models_v2.gl3v.pres.src import DATA_PY, SOSTAV, BuildError, Src

ARCH = {"SBER", "LKOH", "TATN", "NVTK", "VTBR", "ALRS", "AFLT", "HYDR", "MGNT", "MOEX", "RTKM", "MTSS", "MTLR", "IRAO", "OGKB", "PHOR", "LSRG"}


def test_archive_equals_code_and_block_6_1():
    src = Src()
    assert set(sostav.archive17(src)) == ARCH == set(sostav.tickers(src))
    assert len(sostav.archive17(src)) == len(ARCH)


def test_slide_24_original_differs_by_exactly_three_pairs():
    src = Src()
    old = set(sostav.block_list(src, "6.2"))
    assert len(old) == 17
    assert old - ARCH == {"GAZP", "ROSN", "GMKN"}
    assert ARCH - old == {"IRAO", "OGKB", "LSRG"}


def test_rendered_slide_shows_both_lists_and_diff():
    t = build.render_all(Src())["SLAJD_24.md"]
    orig, rest = t.split("## Новые числа")
    assert "GAZP" in orig and "GMKN" in orig and "IRAO" not in orig
    assert "убрать GAZP, ROSN, GMKN; добавить IRAO, OGKB, LSRG" in rest
    assert "молча не исправлен" in rest
    for tick in ARCH:
        assert f"| {tick} |" in rest


def test_slide_6_uses_same_composition():
    t = build.render_all(Src())["SLAJD_6.md"]
    for tick in ARCH:
        assert tick in t.split("## Предлагаемая формулировка")[1]


def test_mutant_code_composition_differs_from_block_refuses():
    live = Src().text(DATA_PY)
    assert '"IRAO"' in live
    with pytest.raises(BuildError, match="состав gl3v"):
        sostav.archive17(Src(overlay={DATA_PY: live.replace('"IRAO"', '"GAZP"', 1)}))


def test_missing_name_row_refuses():
    live = Src().text(SOSTAV)
    cut = "\n".join(ln for ln in live.splitlines() if not ln.startswith("| 14 | IRAO"))
    assert cut != live
    with pytest.raises(BuildError, match="IRAO"):
        build.render_all(Src(overlay={SOSTAV: cut}))
