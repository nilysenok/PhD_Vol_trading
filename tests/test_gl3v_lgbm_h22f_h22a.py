"""Лист В4-H22F: замечания проверки H22A — З2 (граница закрытой пары t⁺ ≤ d), З3 (H = 22), З4 (minobs, RV = 0 / NaN, ничьи, остановка торгов, дата с < 12 бумагами),
сессии выходного дня 2025 и остановка бумаг — на проверенных функциях `lgbm_h22a` (код не меняется). Синтетика.
"""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

import test_gl3v_lgbm_h22f_world as TW
from models_v2.gl3v.lgbm_h22a import anchors, layers as Ly, load, stages
from models_v2.gl3v.lgbm_h22f import frame, run
from models_v2.gl3v.lgbm_h22f import window as W

D64 = np.datetime64("2020-01-10", "ns")
DAY = np.timedelta64(1, "D")


# ---------- З2: граница закрытой пары ----------
def boundary_ok(closed_index) -> bool:
    """Пары с t⁺ = 1, 2, 3 (сутки от D64); даты строк 0…4: закрыто t⁺ ≤ d — числа 0, 1, 2, 3, 3 (пара с t⁺ = d закрыта)."""
    tp = D64 + np.array([1, 2, 3]) * DAY
    date = D64 + np.array([0, 1, 2, 3, 4]) * DAY
    return bool(np.array_equal(closed_index(date, tp)[1], [0, 1, 2, 3, 3]))


def test_z2_closed_pair_boundary_tplus_le_d_and_strict_mutant_is_caught():
    assert boundary_ok(Ly.closed_index)

    def strict(date, tp):  # мутант «t⁺ < d»
        o = np.argsort(tp, kind="stable")
        return o, np.searchsorted(tp[o], date, side="left")
    assert not boundary_ok(strict), "MUTANT-CAUGHT: t⁺ < d"
    print("MUTANT-CAUGHT: закрытая пара t⁺ < d вместо t⁺ ≤ d")


def test_z2_pairs_class_counts_pair_with_tplus_equal_d_on_real_frame_and_mutant_changes_counts():
    root, _ = TW.shared()
    D = frame.build(root, W.FULL)
    n = Ly.Pairs(D["date"].to_numpy("datetime64[ns]"), D["tp"].to_numpy("datetime64[ns]"), D["rv"].to_numpy()).n
    tp, date = D["tp"].to_numpy("datetime64[ns]"), D["date"].to_numpy("datetime64[ns]")
    for i in (5000, 20000, 39000):  # прямой пересчёт числа закрытых пар на трёх строках
        assert n[i] == int((tp <= date[i]).sum())
    later = date > date[0] + 60 * DAY  # после первых сессий у каждой даты есть пара с t⁺ = d
    assert (n - np.searchsorted(np.sort(tp), date, side="left"))[later].min() > 0  # строгий мутант считает меньше на каждой такой строке


# ---------- З3: H = 22 ----------
def _tp_check(pairs_fn) -> bool:
    """Одна бумага, 60 сессий: t⁺ строки i — дата строки i + 22, y — RV той строки."""
    dates = pd.bdate_range("2020-01-01", periods=60)
    P = pd.DataFrame({"date": dates, "ticker": "X", "rv": np.arange(1.0, 61.0)})
    R = pairs_fn(P)
    return bool((R["tp"].iloc[:38].to_numpy() == dates[22:].to_numpy()).all() and (R["y"].iloc[:38].to_numpy() == np.arange(23.0, 61.0)).all()
                and R["tp"].iloc[38:].isna().all())


def test_z3_horizon_is_22_in_constant_default_and_behaviour_and_21_mutant_is_caught():
    assert anchors.H == 22 and Ly_h_default() == 22
    assert _tp_check(anchors.pairs_of)
    assert not _tp_check(lambda P: anchors.pairs_of(P, 21)), "MUTANT-CAUGHT: H = 21"
    print("MUTANT-CAUGHT: H = 21")


def Ly_h_default() -> int:
    return inspect.signature(anchors.pairs_of).parameters["h"].default


def test_z3_full_frame_target_is_22_own_sessions_ahead_on_real_path():
    root, _ = TW.shared()
    D = frame.build(root, W.FULL)
    t = D[D["ticker"] == "SBER"]
    gap = (t["tp"] - t["date"]).dt.days
    assert 28 <= gap.min() and gap.max() <= 40  # 22 рабочих дня = 30…38 суток; календарные 22 суток дали бы 22


# ---------- З4: minobs, RV = 0 и NaN, ничьи ----------
def one(rv) -> pd.DataFrame:
    return pd.DataFrame({"date": pd.bdate_range("2019-01-01", periods=len(rv)), "ticker": "X", "rv": np.asarray(rv, float)})


def test_z4_minobs_126_for_both_anchors_first_value_on_126th_observation():
    A = anchors.roll_anchors(one(np.linspace(1, 2, 300)))
    assert A["am"].iloc[:125].isna().all() and np.isfinite(A["am"].iloc[125])
    assert A["ag"].iloc[:125].isna().all() and np.isfinite(A["ag"].iloc[125])


def test_z4_rv_zero_enters_m252_as_value_and_is_skipped_in_g504():
    rv = np.linspace(1, 2, 300)
    rv[100] = 0.0
    A = anchors.roll_anchors(one(rv))
    assert A["am"].iloc[125] == pytest.approx(rv[:126].mean(), rel=1e-12)  # ноль входит в среднее: 126 наблюдений
    assert np.isnan(A["ag"].iloc[125]) and np.isfinite(A["ag"].iloc[126])  # в g504 ноль пропущен и не считается к minobs
    pos = np.r_[rv[:100], rv[101:127]]
    assert A["ag"].iloc[126] == pytest.approx(np.exp(np.log(pos).mean()), rel=1e-12)


def test_z4_rv_nan_skipped_in_both_anchors_and_not_counted():
    rv = np.linspace(1, 2, 300)
    rv[100] = np.nan
    A = anchors.roll_anchors(one(rv))
    assert np.isnan(A["am"].iloc[125]) and np.isnan(A["ag"].iloc[125]) and np.isfinite(A["am"].iloc[126]) and np.isfinite(A["ag"].iloc[126])
    ok = np.r_[rv[:100], rv[101:127]]
    assert A["am"].iloc[126] == pytest.approx(ok.mean(), rel=1e-12) and A["ag"].iloc[126] == pytest.approx(np.exp(np.log(ok).mean()), rel=1e-12)


def tie_ok(pit) -> bool:
    """Ничья сетки → меньшее значение: равные потери у 0,25 и 0,5 (лучшие), у остальных хуже; и полная ничья → первый элемент сетки."""
    n = 80
    pr = Ly.Pairs(D64 + np.arange(n) * DAY, D64 + (np.arange(n) - 1) * DAY, np.ones(n))  # все пары закрыты (n ≥ MINP)
    loss = {0.0: 3.0, 0.25: 1.0, 0.5: 1.0, 1.0: 2.0}
    f = lambda v: np.full(n, np.exp(loss[float(v)]))  # noqa: E731
    pick = pit(pr, f, (0.0, 0.25, 0.5, 1.0))
    flat = pit(pr, lambda v: np.full(n, 1.5), Ly.GW)
    return bool(pick[-1] == 0.25 and flat[-1] == Ly.GW[0] == 0.0)


def test_z4_grid_tie_takes_smaller_value_and_larger_value_mutant_is_caught(monkeypatch):
    monkeypatch.setattr(Ly.evalq, "qlike", lambda rv, f: np.log(f))  # потеря = ln f: равные f → равные потери
    assert tie_ok(Ly.pit)

    def larger(pr, make, grid, default=0.0):  # мутант: ничья → большее значение
        C = np.column_stack([pr.csum(Ly.evalq.qlike(pr.y, make(v))) for v in grid])
        k = C.shape[1] - 1 - np.argmin(C[:, ::-1], axis=1)
        return np.where(pr.n >= Ly.MINP, np.array(grid, float)[k], default)
    assert not tie_ok(larger), "MUTANT-CAUGHT: ничья → большее"
    print("MUTANT-CAUGHT: ничья сетки → большее значение")


# ---------- остановка торгов, < 12 бумаг, сессии выходного дня ----------
def small_world(n_halted: int = 0, weekend: bool = False):
    """Панель 17 бумаг 2020-01 … 2025-08 (сессии бумаги = строки панели); остановка первых n_halted бумаг на 20 сессий; суббота-сессии 2025 у всех."""
    dates = list(pd.bdate_range("2020-01-01", periods=1450))
    if weekend:
        dates += [pd.Timestamp(x) for x in ("2025-02-01", "2025-02-08", "2025-02-15", "2025-02-22", "2025-03-01", "2025-03-08")]
    dates = sorted(dates)
    rng = np.random.default_rng(3)
    mu = rng.normal(0, 0.5, 17)
    frames = []
    for j, tk in enumerate(load.TICKERS):
        d = pd.DatetimeIndex(dates)
        if j < n_halted:
            d = d[(d < dates[800]) | (d >= dates[820])]
        rv = np.exp(mu[j] - 8 + 0.35 * rng.normal(size=len(d)))
        frames.append(pd.DataFrame({"date": d, "ticker": tk, "rv": rv}))
    P = pd.concat(frames, ignore_index=True)
    F = P[P["date"] >= pd.Timestamp("2021-01-01")].copy()
    F["f"] = F.groupby("ticker")["rv"].transform(lambda s: s.expanding().mean().shift(1).bfill())
    F = F.assign(rv=F.groupby("ticker")["rv"].shift(-22)).dropna(subset=["rv"]).reset_index(drop=True)
    return P, F[["date", "ticker", "rv", "f"]]


def _naive_am(P: pd.DataFrame, tk: str) -> pd.Series:
    s = P[P["ticker"] == tk].sort_values("date").reset_index(drop=True)
    return pd.Series([s["rv"].iloc[max(0, i - 251): i + 1].mean() if i >= 125 else np.nan for i in range(len(s))], index=s["date"])


def test_halt_and_weekend_sessions_anchors_and_pairs_by_own_sessions_and_run_does_not_fail():
    P, F = small_world(n_halted=6, weekend=True)
    A = anchors.pairs_of(anchors.roll_anchors(P))
    for tk in ("AFLT", "SBER"):  # AFLT остановлена на 20 сессий, SBER — нет; суббота-сессии входят в окно как сессии
        s = A[A["ticker"] == tk].sort_values("date").set_index("date")
        assert np.allclose(s["am"].to_numpy(), _naive_am(P, tk).to_numpy(), equal_nan=True)
        assert (s["tp"].iloc[:-22].to_numpy() == s.index[22:].to_numpy()).all()
    cal = P[P["ticker"] == "AFLT"].set_index("date")["rv"].reindex(sorted(set(P["date"]))).rolling(252, min_periods=126).mean()
    own = A[A["ticker"] == "AFLT"].set_index("date")["am"]
    assert not np.allclose(own.loc["2023-06-01":].to_numpy(), cal.loc[own.loc["2023-06-01":].index].to_numpy(), equal_nan=True)  # календарное окно — иное
    D = frame.build(None, W.FULL, P=P[P["date"] < W.FORBIDDEN_FROM], F=F)
    S = run.stages_of(D)
    assert all(np.isfinite(S[k]).all() and (S[k] > 0).all() for k in ("S1", "S2", "S3"))
    assert D["date"].dt.dayofweek.ge(5).any()  # субботние сессии 2025 дошли до кадра


def test_date_with_fewer_than_12_tickers_has_slice_off_and_forecast_unchanged_in_pipeline():
    P, F = small_world(n_halted=6)
    D = frame.build(None, W.FULL, P=P, F=F)
    C = stages.Ctx(D)
    S2 = run.stages_of(D)["S2"]
    cnt = D.groupby("date")["ticker"].transform("size").to_numpy()
    low = (cnt < Ly.MINB) & np.isfinite(C.la)
    assert low.sum() > 0 and (S2[low] == D["f3"].to_numpy()[low]).all()  # срез выключен: прогноз прежний побитно
    assert (S2[~low] != D["f3"].to_numpy()[~low]).any()  # на остальных датах срез действует (тест не тривиален)


def test_slice_acts_with_12_anchors_and_is_off_with_11():
    rng = np.random.default_rng(5)
    f, la = np.exp(rng.normal(size=17)), rng.normal(size=17)
    dt = Ly.Dates(np.zeros(17, "datetime64[ns]"))
    la11, la12 = la.copy(), la.copy()
    la11[11:] = np.nan
    la12[12:] = np.nan
    assert np.array_equal(Ly.xs(f, la11, 0.5, dt), f)
    assert not np.array_equal(Ly.xs(f, la12, 0.5, dt)[:12], f[:12]) and np.array_equal(Ly.xs(f, la12, 0.5, dt)[12:], f[12:])
