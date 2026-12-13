"""T1 цикл 9: справочная строка HAR-C h22 (толкование (81)) — ряд = сохранённый ряд цикла 3B побитно, КЛ выбирается на dev по правилу (24), full с выбранной КЛ, не в зачёт цели."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data, m17_extra
from models_v2.gl3v.kal import spec as kspec
from models_v2.gl3v.t1 import engine
from models_v2.gl3v.t1c9 import c9_harc as H, c9_spec as S
from tests.gl3v_t1c9_helpers import synth


@pytest.fixture
def panel(monkeypatch):
    """Синтетическая панель из 17 бумаг (М17 отказывает при другом числе); «строгие ключи dev» — по ней же, а не по реальной панели."""
    p = synth(2200, tickers=data.TICKERS)
    monkeypatch.setitem(engine._PANELS, "dev", p)
    monkeypatch.setitem(engine._PANELS, "full", p)
    pr = data.pairs(p, S.H)
    pr = pr[(pr["y"] > 0) & (pr["date"].dt.year >= 2017) & (pr["tp"] <= data.CUT["dev"])]
    monkeypatch.setitem(m17_extra._KEYS, S.H, pd.MultiIndex.from_frame(pr[["date", "ticker"]]))
    return p


def test_frame_has_no_warmup_year_and_no_year_after_last(panel):
    f = H.frame("dev")
    assert list(f.columns) == ["date", "ticker", "rv", "f", "tp"] and f["date"].dt.year.min() == 2017 and f["date"].dt.year.max() <= S.LAST_YEAR
    assert (f["f"] > 0).all() and (f["tp"] > f["date"]).all()


def test_cell_is_h22_harc_with_declared_calibrations_and_not_pre_calibrated():
    assert (H.CELL.h, H.CELL.model, H.CELL.included) == (22, "HARC", False) and H.CELL.variants == kspec.NO5 == ("KL1", "KL2", "KL3", "KL4", "KL6", "KL6b")


def test_dev_rows_cover_every_calibration_and_pick_is_declared(panel):
    rows, pick = H.dev()
    assert [r["variant"] for r in rows] == list(kspec.NO5) and pick in (*kspec.NO5, "KL0")
    assert all({"M17", "M17_KL0", "rel_pct", "years_better", "dm_p1", "accepted", "selected"} <= set(r) for r in rows)
    assert sum(r["selected"] for r in rows) == (pick != "KL0") and all(r["accepted"] for r in rows if r["selected"])


@pytest.mark.parametrize("pick", ["KL0", "KL3"])
def test_full_returns_tables_for_the_pick_and_kl0_equals_base(panel, pick):
    T, alt = H.full(pick)
    r = T["harc_full.csv"].iloc[0]
    assert r["variant"] == pick and set(T) == {"harc_full.csv", "harc_years.csv", "harc_tick.csv"}
    if pick == "KL0":
        assert r["M17"] == r["M17_KL0"] and np.array_equal(alt["f"], H.frame("full")["f"])
    else:
        assert r["M17"] != r["M17_KL0"] and "c" in alt.columns


def test_calibration_never_applied_twice_to_the_same_series(panel):
    from models_v2.gl3v.kal import calc as kcalc
    once = kcalc.calibrate(H.frame("dev"), "KL3", H.CELL)
    with pytest.raises(kspec.AlreadyCalibrated):
        kcalc.calibrate(once, "KL3", H.CELL)


def test_real_dev_frame_equals_saved_cycle_3b_series_bitwise():
    saved = pd.read_parquet(S.OUT / "T1-C3B-HARC_h22.parquet", columns=["date", "ticker", "f"])
    got = H.frame("dev")
    m = got.merge(saved, on=["date", "ticker"], how="left", suffixes=("", "_sv"), validate="one_to_one")
    assert len(m) > 20000 and not m["f_sv"].isna().any() and (m["f"].to_numpy() == m["f_sv"].to_numpy()).all()
