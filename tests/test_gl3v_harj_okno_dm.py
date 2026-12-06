"""HARJ-OKNO, тест Дибольда — Мариано на синтетике с известным знаком и независимым расчётом (циклы на `math.fsum`, не `stat.core`). Знак: d = потеря базового − потеря окна, d > 0 — окно лучше.
Вариант «карточка»: d_t — среднее по бумагам, лаг h − 1, HLN, t(T − 1), двусторонний; вариант «проект» — `stat.core` (D_t с весом 1/(17·n_i), лаг h − 1 + ⌈4·(T/100)^{2/9}⌉).
Мутанты: M7 знак разности перепутан; M8 лаг h вместо h − 1; M9 поправка Харви — Лейборна — Ньюболда не применена."""
from __future__ import annotations

import math
from unittest import mock

import numpy as np
import pandas as pd
from scipy import stats as sps

from models_v2.gl3v.common import m17
from models_v2.gl3v.harj_okno import ok_dm as DM
from models_v2.gl3v.stat import core as C
from tests.s_harj_pod_kit import killed

T_DAYS = 400
TICKERS = [f"T{k:02d}" for k in range(17)]


def frames(good: float, bad: tuple, n: int = T_DAYS) -> tuple:
    """(кадр окна, кадр базового): rv = 1; окно с прогнозом `good` (константа), базовое с прогнозом, чередующимся между bad[0] и bad[1] по датам."""
    days = pd.bdate_range("2018-01-01", periods=n)
    rows_w, rows_b = [], []
    for t in TICKERS:
        f_b = np.where(np.arange(n) % 2 == 0, bad[0], bad[1])
        rows_w.append(pd.DataFrame({"date": days, "ticker": t, "rv": 1.0, "f": good}))
        rows_b.append(pd.DataFrame({"date": days, "ticker": t, "rv": 1.0, "f": f_b}))
    return pd.concat(rows_w, ignore_index=True), pd.concat(rows_b, ignore_index=True)


def expected_dm(d, h: int, lag: int) -> dict:
    """Независимый расчёт: Бартлетт, γk = (1/T)Σ(x_t − x̄)(x_{t−k} − x̄), HLN √((T + 1 − 2h + h(h − 1)/T)/T), t(T − 1), двусторонний."""
    d = [float(x) for x in d]
    T = len(d)
    mean = math.fsum(d) / T
    x = [v - mean for v in d]
    g = lambda k: math.fsum(x[t] * x[t - k] for t in range(k, T)) / T  # noqa: E731
    lrv = g(0) + 2.0 * math.fsum((1.0 - k / (lag + 1.0)) * g(k) for k in range(1, lag + 1))
    dm = mean / math.sqrt(lrv / T)
    hln = dm * math.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return {"mean_d": mean, "dm": dm, "dm_hln": hln, "p2": 2.0 * float(sps.t.sf(abs(hln), T - 1))}


def pair(w_good: bool = True) -> pd.DataFrame:
    w, b = frames(1.0, (1.2, 1.4))
    return DM.pair_L(w, b) if w_good else DM.pair_L(b, w)


def check_sign_and_numbers(card_fn=None) -> None:
    card_fn = card_fn or DM.card
    for h in (1, 5):
        L = pair(True)
        r = card_fn(L, h)
        e = expected_dm((L["b"] - L["a"]).groupby(L["date"]).mean().sort_index(), h, h - 1)
        assert r["lag"] == h - 1 and r["mean_d"] > 0 and r["dm_hln"] > 0 and DM.verdict(r) == "лучше", (h, r)
        for k in ("mean_d", "dm", "dm_hln", "p2"):
            assert abs(r[k] / e[k] - 1) < 1e-10, (h, k, r[k], e[k])
        s = card_fn(pair(False), h)  # окно и базовое поменялись местами — знак обратный
        assert s["dm_hln"] < 0 and DM.verdict(s) == "хуже" and abs(s["dm_hln"] + r["dm_hln"]) < 1e-9 * abs(r["dm_hln"]), (h, s)


def test_card_variant_known_sign_and_independent_numbers():
    check_sign_and_numbers()


def test_m7_sign_swapped_is_caught():
    orig = DM.d_card
    with mock.patch.object(DM, "d_card", lambda L: -orig(L)):
        assert killed(check_sign_and_numbers), "мутант «знак разности перепутан» не пойман"


def test_m8_lag_h_instead_of_h_minus_1_is_caught():
    bad = lambda L, h: DM.dm_stat(DM.d_card(L), h, h)  # noqa: E731
    assert killed(check_sign_and_numbers, bad), "мутант «лаг h» не пойман"
    h1 = DM.card(pair(True), 1)
    assert h1["lag"] == 0 and h1["T"] == T_DAYS


def test_m9_hln_not_applied_is_caught():
    with mock.patch.object(C, "hln_factor", lambda T, h: 1.0):
        assert killed(check_sign_and_numbers), "мутант «без поправки HLN» не пойман"
    r = DM.card(pair(True), 5)
    assert abs(r["dm_hln"] / r["dm"] - math.sqrt((T_DAYS + 1 - 10 + 20 / T_DAYS) / T_DAYS)) < 1e-12


def test_project_variant_matches_independent_formula_and_sum_identity():
    L = pair(True)
    n = L.groupby("ticker")["a"].transform("size").to_numpy(float)
    D = pd.Series((L["b"] - L["a"]).to_numpy() / (17 * n)).groupby(L["date"].to_numpy()).sum().sort_index().to_numpy()
    for h in (1, 5):
        lag = h - 1 + math.ceil(4 * (T_DAYS / 100.0) ** (2.0 / 9.0))
        e, r = expected_dm(D, h, lag), DM.project(L, h)
        assert r["lag"] == lag and r["dm_hln"] > 0, r
        for k in ("mean_d", "dm_hln", "p2"):
            assert abs(r[k] / e[k] - 1) < 1e-10, (h, k)
    q = m17.m17(m17.per_ticker(L, ["a", "b"], sorted(L["year"].unique())))
    assert abs(math.fsum(D) - float(q["b"] - q["a"])) < 1e-12  # Σ D_t = М17(b) − М17(a)
    assert abs(C.sum_check(L)) < 1e-12


def test_nw_lrv_equals_fsum_so_silenced_float_flags_hide_nothing():
    """`xc @ xc` на macOS выставляет ложные флаги FP (см. комментарий QUIET); значение совпадает с суммой на `math.fsum`."""
    rng = np.random.default_rng(3)
    d = rng.standard_normal(2325) * 30.0
    for lag in (0, 4, 21):
        with np.errstate(**DM.QUIET):
            got = C.nw_lrv(d, lag)
        x = d - d.mean()
        g = lambda k: math.fsum(float(x[t]) * float(x[t - k]) for t in range(k, len(x))) / len(x)  # noqa: E731
        lrv = g(0) + 2.0 * math.fsum((1.0 - k / (lag + 1.0)) * g(k) for k in range(1, lag + 1))
        assert abs(got / lrv - 1) < 1e-12 and np.isfinite(got)
    assert math.isnan(DM.dm_stat(np.ones(50), 1, 0)["dm"])  # вырожденный ряд — NaN, а не ложное число


def test_per_ticker_counts_known():
    """5 бумаг — окно лучше (d = +0,5 ± 0,1), 3 — хуже (−0,5 ± 0,1), 9 — ровно ноль (±0,1 симметрично): счёт 5 / 3."""
    days, rows = pd.bdate_range("2018-01-01", periods=300), []
    sgn = np.where(np.arange(300) % 2 == 0, 1.0, -1.0)
    for k, t in enumerate(TICKERS):
        shift = 0.5 if k < 5 else (-0.5 if k < 8 else 0.0)
        rows.append(pd.DataFrame({"date": days, "ticker": t, "a": 1.0, "b": 1.0 + shift + 0.1 * sgn}))
    L = pd.concat(rows, ignore_index=True)
    r = DM.tickers_count(L, 1)
    assert (r["n_bumag_luchshe"], r["n_bumag_huzhe"], r["n_bumag"]) == (5, 3, 17), r
    r5 = DM.tickers_count(L, 5)
    assert (r5["n_bumag_luchshe"], r5["n_bumag_huzhe"]) == (5, 3), r5
    sw = DM.tickers_count(L.rename(columns={"a": "b", "b": "a"}), 1)
    assert (sw["n_bumag_luchshe"], sw["n_bumag_huzhe"]) == (3, 5), sw  # знак обратный — счёт зеркальный
