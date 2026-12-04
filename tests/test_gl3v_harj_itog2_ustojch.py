"""HARJ-ITOG2: устойчивость на синтетике с известным ответом (F = k·RV → потеря строки постоянна: QLIKE = 1/k + ln k − 1): без года, без бумаги, D шести чисел, строка «без фильтра», бутстрап детерминирован.
Мутанты по существу (числом, не сверкой с файлом): «устойчивость без фильтра считается с фильтром», «D по трём числам full», «исключение бумаги не пересчитывает тест 2019»."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_h1.kit import load_mutant
from models_v2.gl3v.harj_itog2 import i2_spec as S, i2_ustojch as U

UST = "models_v2.gl3v.harj_itog2.i2_ustojch"
K, K_BAD_YEAR, K_BAD_T = 0.43, 0.45, 0.41  # full: обычная строка, плохой год (все бумаги), плохая бумага (все годы)
KT, KT_BAD = 1.0, 0.8  # тест 2019: обычная бумага (потеря 0 → −100 % от цели), плохая бумага
BAD_YEAR, BAD_T = 2020, "SBER"


def q(k: float) -> float:
    return 1.0 / k + np.log(k) - 1.0


def full_frame() -> pd.DataFrame:
    days = pd.bdate_range("2017-01-02", "2025-12-30")[::5]
    rng, rows = np.random.default_rng(3), []
    for t in S.TICKERS:
        rv = rng.uniform(1e-3, 2e-3, len(days))
        k = np.where(days.year == BAD_YEAR, K_BAD_YEAR, K)
        k = np.full(len(days), K_BAD_T) if t == BAD_T else k
        rows.append(pd.DataFrame({"date": days, "ticker": t, "rv": rv, "f": rv * k, "f_nof": rv * k * 0.5, "tp": days + pd.Timedelta(days=3)}))
    return pd.concat(rows, ignore_index=True)


def make_test_frame() -> pd.DataFrame:
    days = pd.bdate_range("2018-01-02", "2019-12-30")[::3]
    rng, rows = np.random.default_rng(5), []
    for t in S.TICKERS:
        rv = rng.uniform(1e-3, 2e-3, len(days))
        k = np.where(days.year == S.TEST_YEAR, KT_BAD if t == BAD_T else KT, 0.3)  # 2018 (валидация) — другая константа: в тест она не входит
        rows.append(pd.DataFrame({"date": days, "ticker": t, "rv": rv, "f": rv * k, "f_nof": rv * k * 0.5, "tp": days + pd.Timedelta(days=3)}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture(scope="module")
def Z():
    f, t = full_frame(), make_test_frame()
    return {("full", h): f for h in S.HORIZONS} | {("test", h): t for h in S.HORIZONS}


def dev(x: float, goal: float) -> float:
    return 100.0 * (x / goal - 1.0)


def d6(F: float, T: float) -> float:
    """D независимо от кода: наибольшее по модулю из шести отклонений (F и T одинаковы по горизонтам — цели разные)."""
    return max([abs(dev(F, S.FULL_GOAL[h])) for h in S.HORIZONS] + [abs(dev(T, S.TEST_GOAL[h])) for h in S.HORIZONS])


def expected(f_scale: float = 1.0) -> dict:
    """Известные ответы: без плохого года / без обычной бумаги / без плохой бумаги (full и тест). `f_scale` = 1 для «с фильтром», 0.5 для f_nof (F вдвое меньше → k·0.5)."""
    kk, kb, kt = K * f_scale, K_BAD_T * f_scale, K_BAD_YEAR * f_scale
    n_y = float((pd.bdate_range("2017-01-02", "2025-12-30")[::5].year == BAD_YEAR).mean())
    t0 = (1 - n_y) * q(kk) + n_y * q(kt)
    ktt, ktb = KT * f_scale, KT_BAD * f_scale
    T = (16 * q(ktt) + q(ktb)) / 17
    return {"year": (16 * q(kk) + q(kb)) / 17, "tick_good": (15 * t0 + q(kb)) / 16, "tick_bad": t0, "T": T, "T_good": (15 * q(ktt) + q(ktb)) / 16, "T_bad": q(ktt)}


def check_rows(mod, Z, flt: str, scale: float) -> None:
    Fr, Tr = mod.frames(Z, flt)
    y, t = mod.exclusions(Fr, Tr, flt)
    e = expected(scale)
    r = y[y["исключено"] == str(BAD_YEAR)].iloc[0]
    assert r["F1"] == pytest.approx(e["year"]) and r["F22"] == pytest.approx(e["year"])
    assert np.allclose(y[["T1", "T5", "T22"]].to_numpy(), e["T"], rtol=1e-12, atol=0)  # без года тест 2019 не меняется (в том числе без 2019)
    assert r["D_%"] == pytest.approx(d6(e["year"], e["T"]), rel=1e-9)
    g, b = t[t["исключено"] == "AFLT"].iloc[0], t[t["исключено"] == BAD_T].iloc[0]
    assert g["F5"] == pytest.approx(e["tick_good"]) and g["T5"] == pytest.approx(e["T_good"], abs=1e-12)  # без обычной бумаги: тест — среднее по тем же 16
    assert b["F5"] == pytest.approx(e["tick_bad"]) and b["T5"] == pytest.approx(e["T_bad"], abs=1e-12)  # без плохой бумаги: тест пересчитан (не точка по 17)
    assert b["D_%"] == pytest.approx(d6(e["tick_bad"], e["T_bad"]), rel=1e-9) and g["D_%"] == pytest.approx(d6(e["tick_good"], e["T_good"]), rel=1e-9)
    assert set(y["исключено"]) == {str(v) for v in S.YEARS} and set(t["исключено"]) == set(S.TICKERS)


@pytest.mark.parametrize("flt,scale", [("с фильтром", 1.0), ("без фильтра", 0.5)])
def test_exclusions_known_answer_both_filter_rows(Z, flt, scale):
    check_rows(U, Z, flt, scale)


def test_scenario_distinguishes_rows_and_test_dominates(Z):
    e1, e2 = expected(1.0), expected(0.5)
    assert abs(e1["year"] - e2["year"]) > 0.05  # строки «с фильтром» и «без фильтра» различимы по full
    assert abs(dev(e1["T"], S.TEST_GOAL[1])) > max(abs(dev(e1["year"], S.FULL_GOAL[h])) for h in S.HORIZONS)  # тест связывает D: три числа full дали бы другое


MUT = {
    "без_фильтра_считается_с_фильтром": ('return fr.assign(f=fr["f_nof"]) if flt == S.FILTERS[1] else fr', "return fr"),
    "D_по_трём_full": ('"D_%": S.dist(F, T)', '"D_%": max(abs(v) for k, v in dv.items() if k[0] == "F")'),
    "бумага_не_пересчитывает_тест": ('{h: float(Tt[h].drop(t).mean()) for h in S.HORIZONS}', "T0"),
}


def killed(check, *args) -> bool:
    try:
        check(*args)
    except Exception:  # noqa: BLE001 — любой отказ проверки = мутант пойман
        return True
    return False


@pytest.mark.parametrize("tag", list(MUT))
def test_mutants_are_killed(Z, tag):
    old, new = MUT[tag]
    mut = load_mutant(UST, old, new, tag)
    assert killed(lambda: (check_rows(mut, Z, "с фильтром", 1.0), check_rows(mut, Z, "без фильтра", 0.5)))


def test_le_counts_and_boot_d_known():
    c = U.le_counts(pd.Series([1.9, 2.0, 2.0 + 1e-12, 2.5, 3.0, 4.9, 5.1]))
    assert c == {"D_не_выше_2%": 3, "D_не_выше_3%": 5, "D_не_выше_5%": 6, "всего": 7}
    X = {h: np.array([S.FULL_GOAL[h] * 1.01, S.FULL_GOAL[h] * 0.96, np.nan]) for h in S.HORIZONS}
    T = {h: S.TEST_GOAL[h] * 1.03 for h in S.HORIZONS}
    d = U.boot_d(X, T)
    assert d[0] == pytest.approx(3.0) and d[1] == pytest.approx(4.0) and np.isnan(d[2])  # реплика 1: тест 3 % связывает; реплика 2: full −4 % связывает; три числа full дали бы 1 и 4
    T6 = {h: S.TEST_GOAL[h] * 0.94 for h in S.HORIZONS}
    assert U.boot_d(X, T6)[0] == pytest.approx(6.0)


def test_bootstrap_deterministic_and_shares(Z, monkeypatch):
    monkeypatch.setattr(S, "BOOT_B", 60)
    a, b = U.boot_table(Z), U.boot_table(Z)
    pd.testing.assert_frame_equal(a, b)
    drows = a[a["величина"].str.startswith("D")]
    assert len(drows) == 2 and set(drows["фильтр"]) == set(S.FILTERS)
    for _, s in drows.iterrows():
        assert 0.0 <= s["доля_D_не_выше_2%"] <= s["доля_D_не_выше_3%"] <= s["доля_D_не_выше_5%"] <= 1.0
    assert (a["B"] == 60).all() and (a["невалидных"] == 0).all()
