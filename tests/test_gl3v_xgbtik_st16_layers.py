"""xgbtik st16 (круг 7, лист Л2): слои пол / срез / срез → пол — известный ответ на синтетике, вложение (w = 0, κ = 0 → вход побитно), тождество среднего ln F по дате,
PIT по закрытым парам (t⁺ ≤ d), мутанты: пары по дате d вместо t⁺, якорь без центрирования, якорь со сдвигом +1 день."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.xgbtik import st16_layers as L

NT = 14  # бумаг на дате (≥ MINB = 12)


def day_block(n_days: int = 6, seed: int = 1):
    rng = np.random.default_rng(seed)
    date = np.datetime64("2018-01-01") + np.repeat(np.arange(n_days), NT).astype("timedelta64[D]")
    f = np.exp(rng.normal(-8, 0.4, n_days * NT))
    la = rng.normal(-8, 0.5, n_days * NT)
    return date.astype("datetime64[ns]"), f, la


def test_xs_known_answer_one_date():
    date, f, la = day_block(1)
    dt = L.Dates(date)
    lf, mk, ma = np.log(f), np.log(f).mean(), la.mean()
    for w in (0.25, 0.5, 1.0):
        out = L.xs(f, la, w, dt)
        want = mk + (1 - w) * (lf - mk) + w * (la - ma)  # (1−w)·своя отн. часть + w·отн. уровень, рыночная часть сохранена
        assert np.allclose(np.log(out), want, atol=1e-12)
    assert np.allclose(np.log(L.xs(f, la, 1.0, dt)) - mk, la - ma, atol=1e-12)  # w = 1: относительная часть — чисто якорь


def test_xs_keeps_market_part_each_date():
    date, f, la = day_block(5)
    dt = L.Dates(date)
    out = L.xs(f, la, 0.6, dt)
    for k in range(5):
        m = slice(k * NT, (k + 1) * NT)
        assert abs(np.log(out[m]).mean() - np.log(f[m]).mean()) < 1e-12


def test_xs_w0_and_few_tickers_return_input_bitwise():
    date, f, la = day_block(3)
    dt = L.Dates(date)
    assert np.array_equal(L.xs(f, la, 0.0, dt), f)
    la2 = la.copy()
    la2[:3] = np.nan  # на первой дате бумаг с якорем 11 < MINB = 12: срез на дате выключен, у бумаг без якоря — f
    out = L.xs(f, la2, 1.0, dt)
    assert np.array_equal(out[:NT], f[:NT]) and not np.array_equal(out[NT:], f[NT:])


def test_floor_known_answer():
    f, g = np.array([1.0, 5.0, 2.0, 3.0]), np.array([4.0, 4.0, np.nan, 1.0])
    assert np.allclose(L.floor(f, 1.0, g), [4.0, 5.0, 2.0, 3.0])  # пол поднимает только ниже κ·g; g без значения — не действует
    assert np.allclose(L.floor(f, 0.5, g), [2.0, 5.0, 2.0, 3.0])
    assert np.array_equal(L.floor(f, 0.0, g), f)  # κ = 0 → вход побитно


def pairs_line(n: int = 140, step: int = 22):
    """Одна бумага, дата i, цель на i + step; факт RV = g (g = 1), прогноз f = 0,1·g: лучшая κ сетки — 1,0 (потеря 0)."""
    d = (np.arange(n) + np.datetime64("2018-01-01").astype("int64")).astype("datetime64[D]").astype("datetime64[ns]")
    tp = d + np.timedelta64(step, "D")
    return d, tp, np.ones(n), np.full(n, 0.1), np.ones(n)


def test_pit_picks_known_kappa_after_warmup():
    d, tp, y, f, g = pairs_line()
    pr = L.Pairs(d, tp, y)
    f2, k = L.floor_pit(pr, f, g)
    n = pr.n
    assert (k[n < L.MINP] == 0).all() and (k[n >= L.MINP] == 1.0).all()  # < 60 закрытых пар — κ = 0; затем известная лучшая κ
    assert np.array_equal(f2[n < L.MINP], f[n < L.MINP]) and np.allclose(f2[n >= L.MINP], 1.0)
    assert (n >= L.MINP).any() and (n < L.MINP).any()


def test_pit_uses_only_closed_pairs_and_ignores_future_rv():
    d, tp, y, f, g = pairs_line()
    base = L.floor_pit(L.Pairs(d, tp, y), f, g)[1]
    i0 = 100
    y2 = y.copy()
    y2[i0 - 21:] *= 50  # пары, чья цель позже даты i0 (tp = i + 22 > i0 при i ≥ i0 − 21), изменены
    k2 = L.floor_pit(L.Pairs(d, tp, y2), f, g)[1]
    assert np.array_equal(base[: i0 + 1], k2[: i0 + 1])  # параметры дат ≤ i0 не видят их
    assert not np.array_equal(base, k2)


def test_mutant_pairs_by_date_not_by_target_is_caught(monkeypatch):
    """Мутант «d ≤ D вместо t⁺ ≤ D»: параметр даты видит ещё не закрытые пары — инвариантность к будущему RV ломается."""
    d, tp, y, f, g = pairs_line()
    monkeypatch.setattr(L, "closed_index", lambda date, tp_: (np.argsort(date, kind="stable"), np.searchsorted(np.sort(date), date, side="right")))
    i0 = 100
    y2 = y.copy()
    y2[i0 - 21:] *= 50
    a = L.floor_pit(L.Pairs(d, tp, y), f, g)[1]
    b = L.floor_pit(L.Pairs(d, tp, y2), f, g)[1]
    assert not np.array_equal(a[: i0 + 1], b[: i0 + 1])


def test_mutant_xs_without_centering_breaks_identity():
    date, f, la = day_block(4)
    dt = L.Dates(date)

    def xs_bad(f_, la_, w, dt_):  # якорь без центрирования: ln F = ln f + w·(la − ln f)
        return np.exp(np.log(f_) + w * (la_ - np.log(f_)))

    for k in range(4):
        m = slice(k * NT, (k + 1) * NT)
        assert abs(np.log(L.xs(f, la, 0.7, dt)[m]).mean() - np.log(f[m]).mean()) < 1e-12
        assert abs(np.log(xs_bad(f, la, 0.7, dt)[m]).mean() - np.log(f[m]).mean()) > 1e-3


def test_s3_is_floor_over_s2():
    date, f, la = day_block(30)
    g = np.exp(la + 0.3)
    n = len(f)
    d = date
    pr = L.Pairs(d, d + np.timedelta64(22, "D"), np.exp(la))
    r = L.three_stages(pr, L.Dates(date), f, la, g)
    assert np.array_equal(r["S3"], L.floor(r["S2"], r["k3"], g)) and np.array_equal(r["S1"], L.floor(f, r["k1"], g))
    assert r["S1"].shape == (n,)


def panel(n_days=700, nt=14, seed=3):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-05", periods=n_days)
    return pd.DataFrame({"date": np.repeat(dates, nt), "ticker": np.tile([f"T{i:02d}" for i in range(nt)], n_days), "rv": np.exp(rng.normal(-8, 0.5, n_days * nt))})


def test_anchors_known_answer_and_window_ends_at_d():
    P = panel(n_days=300, nt=2)
    A = L.roll_anchors(P).set_index(["ticker", "date"])
    s = P[P["ticker"] == "T00"].set_index("date")["rv"]
    d = s.index[200]
    assert np.isclose(A.at[("T00", d), "am"], s.iloc[200 - 251:201].mean() if 200 >= 251 else s.iloc[:201].mean())  # окно по день d включительно
    assert np.isclose(A.at[("T00", d), "ag"], np.exp(np.log(s.iloc[:201]).mean()))
    assert np.isnan(A.at[("T00", s.index[100]), "am"])  # меньше 126 наблюдений — нет якоря


def test_mutant_anchor_shifted_forward_sees_future(monkeypatch):
    """Якорь даты d не зависит от RV после d; мутант (окно со сдвигом +1 день) — зависит."""
    P = panel(n_days=300, nt=2)
    d = P["date"].unique()[200]
    P2 = P.copy()
    P2.loc[P2["date"] > d, "rv"] *= 9
    a, b = L.roll_anchors(P), L.roll_anchors(P2)
    mk = a["date"] <= d
    assert np.array_equal(a.loc[mk, ["am", "ag"]].to_numpy(), b.loc[mk, ["am", "ag"]].to_numpy(), equal_nan=True)
    shifted = lambda X: X.assign(am=X.groupby("ticker")["am"].shift(-1), ag=X.groupby("ticker")["ag"].shift(-1))  # noqa: E731  (мутант: значение завтрашнего дня)
    sa, sb = shifted(a), shifted(b)
    assert not np.array_equal(sa.loc[mk, "am"].to_numpy(), sb.loc[mk, "am"].to_numpy(), equal_nan=True)


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_qlike_pair_with_nonpositive_rv_is_zero_loss(bad):
    assert L.qlike(np.array([bad, 2.0]), np.array([1.0, 2.0])).tolist() == [0.0, 0.0]
    assert L.qlike(np.array([4.0]), np.array([2.0]))[0] == pytest.approx(2.0 - np.log(2.0) - 1.0)
