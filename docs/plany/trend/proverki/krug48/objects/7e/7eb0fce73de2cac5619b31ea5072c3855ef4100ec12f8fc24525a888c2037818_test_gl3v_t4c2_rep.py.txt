"""Р3-T4R: отчёт цикла 2 (`t4c2.rep`) — числа full против FIX_h5, Холм по m = 9, N на день регистрации, --check не пишет и ловит подмену."""
from __future__ import annotations

import shutil

import numpy as np
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c2 import rep
from tests.gl3v_t4c2_helpers import mutant

pytestmark = pytest.mark.skipif(not rep.UNIT.exists(), reason="нет единицы h5 (счёт не запускался)")


@pytest.fixture(scope="module")
def tabs():
    return rep.tables()


def test_full_numbers_equal_fix_and_f_is_b0(tabs):
    f = tabs["full"].set_index("series")["m17_full"]
    assert f["F"] == f["H"] and abs(round(f["H"], 4) - 0.6106) < 1e-12 and abs(round(f["X"], 4) - 0.6321) < 1e-12 and abs(round(f["L"], 4) - 0.6474) < 1e-12
    assert tabs["stats"].set_index("base").loc["H", ["n_better", "n_worse", "same_series"]].tolist() == [0, 0, True]


def test_check_fix_refuses_substituted_number(tabs):
    m = tabs["full"].set_index("series")["m17_full"].copy()
    rep.check_fix(m)
    m["X"] += 0.001
    with pytest.raises(SystemExit):
        rep.check_fix(m)


def test_holm_family_is_nine_not_row_count_and_mutation_caught(tabs):
    s = tabs["stats"].set_index("base")
    assert np.isclose(s.loc["X", "p_holm_m9"], min(1.0, 9 * s.loc["X", "p1"]))
    m = mutant("rep", ('WINDOWS["full"], reg.H, 9', 'WINDOWS["full"], reg.H, 3'), tag="holm3")
    assert not np.isclose(m.tables()["stats"].set_index("base").loc["X", "p_holm_m9"], s.loc["X", "p_holm_m9"])


def test_n_registered_ignores_later_registrations(monkeypatch):
    rows = reestr.read()
    n = rep.n_registered()
    extra = dict(rows[-1], kind="reg", id="LATER.X", scope="dev", h="5")
    monkeypatch.setattr(reestr, "read", lambda *a, **k: rows + [extra])
    assert rep.n_registered() == n


def test_check_reads_only_and_catches_substituted_number(tmp_path, monkeypatch):
    for n in rep.outputs.__globals__["NAMES"].values():
        shutil.copy(rep.DOC / f"{n}.csv", tmp_path / f"{n}.csv")
    shutil.copy(rep.DOC / "C2_DEV.md", tmp_path / "C2_DEV.md")
    monkeypatch.setattr(rep, "DOC", tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    rep.main(["--check"])
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    p = tmp_path / "C2_FULL.csv"
    p.write_text(p.read_text(encoding="utf-8").replace("0.61", "0.60", 1), encoding="utf-8")
    with pytest.raises(SystemExit):
        rep.main(["--check"])
