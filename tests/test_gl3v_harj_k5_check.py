"""HARJ-K5, `--check`: ничего не пишет, зелёный на собранных выходах, ловит правку таблицы и FILTR.csv (синтетика во временном каталоге; контроль воспроизведения подменён «ok»)."""
from __future__ import annotations

import pytest

from models_v2.gl3v.harj_k5 import k5_komanda as R, k5_reg as reg, k5_spec as S, k5_vyhody as O
from tests.test_gl3v_harj_k5_poryadok import pipeline_run, snapshot


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    yield from pipeline_run(tmp_path_factory, "k5c", False)


def test_check_does_not_write_and_is_green(pipeline):
    assert reg.check() == [] and O.check() == []
    before = snapshot(pipeline)
    assert R.main(["--check"]) == 0
    assert snapshot(pipeline) == before


@pytest.mark.parametrize("name,old,new", [("STUPENI.csv", "k5-W5,", "k5-W5x,"), ("TIKERY.csv", "K5.", "K5x."), ("REZULTAT.md", "Номер попытки: 5", "Номер попытки: 4")])
def test_check_detects_edit(pipeline, name, old, new):
    p = S.DOCS / name
    orig = p.read_text(encoding="utf-8")
    assert old in orig
    p.write_text(orig.replace(old, new, 1), encoding="utf-8")
    try:
        assert any(name in b for b in O.check())
    finally:
        p.write_text(orig, encoding="utf-8")
