"""Р4-DMF: итоговая статистика (`final_stat`): известный ответ DM/бутстрапа/интервала, Холм по объявленному семейству, одностороннее направление; мутанты «Холм по всем 18», «N = строки», «двусторонний p»."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from models_v2.gl3v.common import stats
from models_v2.gl3v.stat import boot, core, final_stat as FS


def synth_L(T=250, gain=0.08, seed=3):
    """17 бумаг, T дат; a = гибрид (лучше на gain в среднем), b = эталон; общий дневной шум разности."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 0.2, T)
    dates = pd.bdate_range("2018-01-02", periods=T)
    rows = [pd.DataFrame({"date": dates, "ticker": f"T{k:02d}", "b": 2.0, "a": 2.0 - gain - z - rng.normal(0, 0.02, T), "rv": 1.0, "year": 2018}) for k in range(17)]
    return pd.concat(rows, ignore_index=True)


def test_holm_declared_m_not_rows_and_mutants_caught():
    p = [0.001, 0.01, 0.2]
    got = FS.holm_decl(p, "main")
    assert list(got) == pytest.approx([0.009, 0.08, 1.0])  # m = 9: 9·0,001; 8·0,01; min(1, 7·0,2)
    assert list(stats.holm(np.array(p), 18)) != pytest.approx(list(got))  # мутант: Холм по всем 18 сравнениям двух семейств
    assert list(stats.holm(np.array(p), len(p))) != pytest.approx(list(got))  # мутант: N = число строк
    assert list(FS.holm_decl(p, "new_old")) == pytest.approx([0.012, 0.11, 1.0])  # m = 12: третье семейство
    with pytest.raises(ValueError):
        FS.holm_decl([0.01] * 10, "main")


def test_adjust_holm_is_per_family_and_window():
    rows = [{"family": f, "window": w, "p1": 0.01, "p_boot": 0.01} for f in ("main", "extended") for w in ("full", "dev")]
    FS.adjust(rows)
    assert all(r["p_holm"] == pytest.approx(0.09) for r in rows)  # одна строка в семействе и окне, m = 9; не 36 и не 18
    assert all(r["status_raw"] == FS.STATUS[2] or r["p_holm"] >= 0.05 for r in rows)


def test_status_two_of_two_one_of_two_none():
    assert FS.status_of(0.01, 0.01) == FS.STATUS[2]
    assert FS.status_of(0.20, 0.01) == FS.STATUS[1] and FS.status_of(0.01, 0.20) == FS.STATUS[1]
    assert FS.status_of(0.20, 0.20) == FS.STATUS[0] and FS.status_of(float("nan"), 0.01) == FS.STATUS[1]


def test_pair_stats_known_answer_one_sided_and_ci():
    L = synth_L()
    r = FS.pair_stats(L, 1, B=1999)
    D = core.d_series(L).to_numpy()
    assert r["sum_check"] == pytest.approx(0.0, abs=1e-12) and r["delta_pct"] == pytest.approx(100 * (1 - L["a"].mean() / L["b"].mean()))
    assert r["p1"] < 0.01 and r["ci_lo"] > 0 and r["ci_lo"] < r["delta_pct"] < r["ci_hi"]
    t = core.dm_from_d(D, 1)
    assert r["p1"] == pytest.approx(float(sps.t.sf(t["dm_hln"], len(D) - 1)))  # одностороннее «гибрид лучше»
    two_sided = 2 * float(sps.t.sf(abs(t["dm_hln"]), len(D) - 1))
    assert two_sided == pytest.approx(2 * r["p1"]) and r["p1"] != pytest.approx(two_sided)  # мутант «двусторонний p» отличим
    worse = FS.pair_stats(synth_L(gain=-0.08), 1, B=999)
    assert worse["p1"] > 0.99 and worse["delta_pct"] < 0 and worse["ci_hi"] < 0  # перепутанный знак: гибрид хуже — p близко к 1


def test_boot_p_equals_boot_m17_and_ci_from_same_resamples():
    L = synth_L(T=120)
    a = FS.boot_p_ci(L, 5, 999)
    b = boot.boot_m17(L, 5, 999)
    assert a["p_boot"] == b["p_boot"]  # тот же поток повторных выборок (seed 2811)
    lam = np.concatenate([la for _, la in boot.resample(L, 5, 999, boot.SEED)])
    assert a["ci_lo"] == pytest.approx(float(np.percentile(-lam, 2.5))) and a["ci_hi"] == pytest.approx(float(np.percentile(-lam, 97.5)))  # Δ* = −Λ*
    assert a["ci_lo"] < a["ci_hi"]


def test_degenerate_pair_p_is_one_and_ci_zero():
    L = synth_L(T=60)
    L["a"] = L["b"]
    r = FS.pair_stats(L, 22, B=99)
    assert r["p1"] == 1.0 and r["p_boot"] == 1.0 and (r["ci_lo"], r["ci_hi"]) == (0.0, 0.0) and "тождественны" in r["note"]
