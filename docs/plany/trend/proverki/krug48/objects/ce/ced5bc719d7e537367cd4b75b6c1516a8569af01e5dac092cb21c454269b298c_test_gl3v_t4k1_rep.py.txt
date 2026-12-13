"""Р8-K1: отчёты — `--check` только читает, ловит подмену числа, не зависит от строк чужих циклов реестра (№ 123, 178, 215, 222 г)."""
import hashlib
import shutil

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4k1 import rep, repdev, repfull, reg as RG

NAMES = ["K1_DEV.md", "K1_R1.csv", "K1_YEARS.csv", "K1_TICK.csv", "K1_FULL.md", "K1_FULL.csv"]


def _sha():
    return {n: hashlib.sha256((RG.DOC / n).read_bytes()).hexdigest() for n in NAMES}


@pytest.fixture(scope="module")
def built():
    return rep.targets()


def test_check_is_green_and_writes_nothing():
    before = _sha()
    mt = {n: (RG.DOC / n).stat().st_mtime_ns for n in NAMES}
    assert rep.check() == []
    assert _sha() == before and {n: (RG.DOC / n).stat().st_mtime_ns for n in NAMES} == mt


def test_check_catches_substituted_number(monkeypatch, built):
    bad = dict(built)
    bad["K1_DEV.md"] = built["K1_DEV.md"].replace("0,23243", "0,23244", 1)
    assert bad["K1_DEV.md"] != built["K1_DEV.md"]
    monkeypatch.setattr(rep, "targets", lambda: bad)
    assert any("K1_DEV.md" in m for m in rep.check())


def test_check_catches_flipped_better_worse_and_sign(monkeypatch, built):
    bad = dict(built)
    bad["K1_FULL.md"] = built["K1_FULL.md"].replace("| A |", "| X |", 1)
    monkeypatch.setattr(rep, "targets", lambda: bad)
    assert rep.check()


def test_closed_report_independent_of_foreign_registry_rows(tmp_path):
    p = tmp_path / "R.csv"
    shutil.copy(reestr.REESTR, p)
    reestr.register("T9FOREIGN.X", "T9", "Z", "dev", "a", "b", "", p, h=1)
    assert repdev.build(p) == repdev.build()


def test_write_refuses_to_overwrite_different_content(monkeypatch, built, tmp_path):
    monkeypatch.setattr(RG, "DOC", tmp_path)
    (tmp_path / "K1_DEV.md").write_text("иное", encoding="utf-8")
    monkeypatch.setattr(rep, "targets", lambda: built)
    with pytest.raises(SystemExit):
        rep.write()
    assert (tmp_path / "K1_DEV.md").read_text(encoding="utf-8") == "иное"


def test_unknown_flag_refuses_without_write():
    before = _sha()
    for a in (["--help"], ["--chek"], [], ["--write", "--check"]):
        with pytest.raises(SystemExit):
            rep.main(a)
    assert _sha() == before


def test_full_report_has_four_families_three_h_two_windows(built):
    import pandas as pd
    import io
    df = pd.read_csv(io.StringIO(built["K1_FULL.csv"]))
    assert len(df) == 4 * 3 * 2 and set(df["family"]) == set("ABCD") and set(df["window"]) == {"full", "2022-2025"}
    assert (df["p_holm"] >= df["p1"] - 1e-15).all()                      # Холм не уменьшает p
    assert (df["T"].groupby([df["window"]]).nunique() == 1).all()


def test_holm_uses_declared_m_not_row_count():
    from models_v2.gl3v.common import stats
    assert abs(float(stats.holm([0.01], 3)[0]) - 0.03) < 1e-12           # m = 3 при одной строке; m = число строк дало бы 0,01
