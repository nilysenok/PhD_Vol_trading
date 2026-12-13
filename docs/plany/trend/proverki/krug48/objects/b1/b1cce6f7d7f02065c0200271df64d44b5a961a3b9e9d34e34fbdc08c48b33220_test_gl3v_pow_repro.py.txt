"""Р7-POW: воспроизведение R1 гибрида и R2/A5 моделей на реальных dev-рядах — p, T, лаг и эффекты равны отчётам и боевым функциям. Данные ≥ 2022 и full не читаются (сторож)."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import stats
from models_v2.gl3v.pow import dpair as data
from models_v2.gl3v.pow import mde
from models_v2.gl3v.stat import core as sc

# Числа отчётов: эффект (% к базе) и p DM — C9_DEV.md (F5c, HS22), C10_CARD_h1.md:68–69 (HG: +2,29 %, SE 1,27, p 0,036), C9_DEV.md 22.2 (HS22 +2,96 %, p 0,005), 5.2 (F5c +1,15 %, p 0,054)
PRINTED = {1: (2.29, 0.036, 1.27), 5: (1.15, 0.054, 0.71), 22: (2.96, 0.005, 1.13)}


@pytest.fixture(scope="module")
def hyb():
    return {h: data.hybrid_pair(h) for h in (1, 5, 22)}


@pytest.mark.parametrize("h", [1, 5, 22])
def test_hybrid_pair_equals_stat_card_and_printed(hyb, h):
    P = hyb[h]
    r = mde.analyse(P["x"], P["dates"], h, "r1")
    ref = sc.dm_from_d(P["D"], h)
    assert (r["T"], r["lag"]) == (ref["T"], ref["lag"]) and r["p1"] == pytest.approx(ref["p1"], rel=1e-10)
    eff, p, se = PRINTED[h]
    assert round(100 * r["mean"] / P["m17_base"], 2) == pytest.approx(eff, abs=0.006)
    assert round(r["p1"], 3) == pytest.approx(p, abs=0.0006)
    assert 100 * r["se"] / P["m17_base"] == pytest.approx(se, abs=0.006)         # SE карточки (MDE = 2,123·SE)


@pytest.mark.parametrize("h", [1, 5, 22])
def test_sum_of_d_equals_m17_difference(hyb, h):
    """Σ_t D_t = М17(base) − М17(alt) (STAT_CARD): среднее ряда x = T·D_t равно разности М17."""
    P = hyb[h]
    assert float(np.sum(P["D"])) == pytest.approx(float(np.mean(P["x"])), rel=1e-12)
    assert float(np.mean(P["x"])) / P["m17_base"] > 0                            # действующий F лучше B0 на dev


@pytest.mark.parametrize("h", [1, 5, 22])
@pytest.mark.parametrize("fam,base,alt", [("lgb", "S2a", "S5a"), ("xgb", "T2-X1a", "T2-X1d")])
def test_gbm_pair_equals_common_stats_dm(h, fam, base, alt):
    P = data.gbm_pair(fam, base, alt, h)
    r = mde.analyse(P["x"], P["dates"], h, "nw")
    ref = stats.dm(P["L"], "_b", "_c", h)["nw"]
    assert r["lag"] == ref["lag"] == stats.lag_for(h) and r["p1"] == pytest.approx(ref["p1"], rel=1e-10) and r["t"] == pytest.approx(ref["t"], rel=1e-10)


def test_guard_dev_only(hyb):
    """Все даты прогноза рядов ≤ 2021-12-31; число строк = ключам строгого dev."""
    for h, P in hyb.items():
        assert pd.Timestamp(P["dates"].max()) <= pd.Timestamp("2021-12-31")
        assert P["n_rows"] == data.N_KEYS[h]
    L = data.gbm_pair("lgb", "S2a", "S5a", 22)["L"]
    assert L["date"].max() <= pd.Timestamp("2021-12-31") and len(L) == data.N_KEYS[22]


def test_guard_refuses_dates_after_dev(tmp_path):
    d = pd.DataFrame({"date": pd.to_datetime(["2021-12-30", "2022-01-03"]), "x": [1, 2]})
    with pytest.raises(SystemExit):
        data._guard_dates(d)


def test_hybrid_cached_input_sha_changes_with_content(tmp_path):
    p = tmp_path / "a.bin"
    p.write_bytes(b"abc")
    s1 = data.sha_file(p)
    p.write_bytes(b"abd")
    assert data.sha_file(p) != s1
