"""L3: прогнозы не заглядывают вперёд в самой команде (dannye.md Д2).

Единица: σ на баре t берётся из строки прогноза с датой <= t (V41:1198-1213) и не меняется
при подмене прогнозов дат > t. Интеграция (реальный SBER, ~2.5 мин) — в конце файла.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_S = Path(__file__).resolve().parents[2] / "scripts" / "diap"
sys.path[:0] = [str(_S), str(_S / "legacy_c22a4b3")]

import l3_dvizhok as dv  # noqa: E402


def _forecast(dates, base=0.01):
    return pd.DataFrame({"date": dates, "ticker": "X",
                         "sigma_h1": base + np.arange(len(dates)) * 1e-4,
                         "sigma_h5": base + np.arange(len(dates)) * 2e-4,
                         "sigma_h22": base + np.arange(len(dates)) * 3e-4})


def test_l3_bezzagljad_sigma_to_zhe_chislo_na_date_bara():
    bars = pd.bdate_range("2020-01-06", periods=40)
    vp = _forecast(bars)
    sig = dv._sigma_dict(vp, "X", bars, len(bars))
    np.testing.assert_allclose(sig["h1"], vp["sigma_h1"].values)  # день t -> прогноз дня t, не t+1


def test_l3_bezzagljad_podmena_buduschih_dat_ne_menyaet_proshloe():
    bars = pd.bdate_range("2020-01-06", periods=40)
    vp = _forecast(bars)
    vp2 = vp.copy()
    t = 20
    vp2.loc[t + 1:, ["sigma_h1", "sigma_h5", "sigma_h22"]] = 9.9  # подмена дат > t
    a = dv._sigma_dict(vp, "X", bars, 40)
    b = dv._sigma_dict(vp2, "X", bars, 40)
    for h in a:
        np.testing.assert_array_equal(a[h][:t + 1], b[h][:t + 1])
        assert (b[h][t + 1:] == 9.9).all()


def test_l3_bezzagljad_bar_bez_prognoza_beret_proshlyj_ne_budushchij():
    bars = pd.bdate_range("2020-01-06", periods=10)
    vp = _forecast(bars[[0, 1, 5, 6, 7, 8, 9]])  # прогнозов за 3–5-й бары нет
    s = dv._sigma_dict(vp, "X", bars, 10)["h1"]
    assert s[3] == s[2] == s[1]                   # дыра: берётся последний известный
    assert s[5] == vp["sigma_h1"].values[2]


def test_l3_bezzagljad_do_nachala_prognozov_nan():
    bars = pd.bdate_range("2020-01-06", periods=10)
    vp = _forecast(bars[4:])
    s = dv._sigma_dict(vp, "X", bars, 10)["h1"]
    assert np.isnan(s[:4]).all() and not np.isnan(s[4:]).any()


# ── интеграция: настоящий движок на SBER (~2,5 мин), подмена прогнозов дат >= 2024-01-01 ──
DANNYE = Path(__file__).resolve().parents[2] / "moex_volatility/results/final/strategies/data"
CUT = pd.Timestamp("2024-01-01")


@pytest.mark.skipif(not (DANNYE / "vpred_aligned.parquet").exists(), reason="нет данных диссертации")
def test_l3_bezzagljad_integr_sber_podmena_prognozov_posle_cut():
    daily = pd.read_parquet(DANNYE / "ohlcv_daily_full.parquet")
    vp = pd.read_parquet(DANNYE / "vpred_aligned.parquet")
    vp2 = vp.copy()
    m = vp2["date"] >= CUT
    for c in ("sigma_h1", "sigma_h5", "sigma_h22"):
        vp2.loc[m, c] = vp2.loc[m, c] * 3 + 0.01
    k = ["strategy", "approach", "test_year", "date"]
    base = pd.DataFrame(dv.pozicii_tikera("SBER", daily, vp)[0], columns=dv.COLUMNS)
    new = pd.DataFrame(dv.pozicii_tikera("SBER", daily, vp2)[0], columns=dv.COLUMNS)
    j = base.merge(new, on=k, suffixes=("_b", "_n"))
    assert len(j) == len(base) == len(new)
    izm = (j["position_b"] - j["position_n"]).abs() > 1e-9
    assert not izm[j["date"] < CUT].any(), "позиция дня t < cut изменилась при подмене прогнозов дат >= cut"
    assert izm[j["date"] >= CUT].any(), "тест без силы: подмена не меняет ни одной позиции после cut"
    assert not izm[j["approach"] == "A"].any()  # подход A от прогнозов не зависит
