"""K7-5a/5b (лист Р5-C7B): PIT фактора и долей, бумага не входит в свой фактор, граница dev; мутанты класса № 128/113, 6, 7, 9 карточки h5."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c7 import cp_decomp as D
from models_v2.gl3v.t4c7 import cp_load as L

P, S, K = 17, 220, L.SLOTS
TK = tuple(f"T{i:02d}" for i in range(P))


def make(seed=0):
    rng = np.random.default_rng(seed)
    b = np.linspace(0.5, 1.5, P)
    f = rng.normal(size=(S, K))
    R = b[None, None, :] * f[:, :, None] + 0.3 * rng.normal(size=(S, K, P))
    R[rng.random(R.shape) < 0.02] = np.nan
    rvo = np.nansum(R ** 2, axis=1) + 0.25 * rng.random((S, P))
    return L.Panel(pd.bdate_range("2018-01-01", periods=S), R, np.isfinite(R).sum(1), rvo, TK)


def corrupt_from(pn, s):
    """Копия панели с мусором в сессиях ≥ s (будущее для сессии s − 1)."""
    rng = np.random.default_rng(99)
    R = pn.R.copy()
    R[s:] = 10 * rng.normal(size=R[s:].shape)
    rvo = pn.rvo.copy()
    rvo[s:] = 1e3
    return L.Panel(pn.dates, R, pn.nb, rvo, pn.tickers)


def same(a, b):
    return a["beta"] == b["beta"] and np.array_equal(a["sig"], b["sig"], equal_nan=True) and np.array_equal(a["W"], b["W"])


def loadings_are_pit(fn, pn, s, i):
    """Нагрузки и β сессии s не меняются от порчи данных сессий ≥ s (на момент d известна история < d)."""
    return same(fn(pn, s, i), fn(corrupt_from(pn, s), s, i))


def test_loadings_do_not_see_day_d_or_later():
    pn = make()
    assert loadings_are_pit(L.factor, pn, 150, 3)


def test_mutant_window_with_day_d_is_caught():
    """Нагрузки по 120 сессиям ≤ d (с днём d): порча дня d меняет β."""
    mut = lambda pn, s, i: L.factor(pn, s + 1, i)
    assert not loadings_are_pit(mut, make(), 150, 3)


def test_mutant_window_with_day_d_plus_1_is_caught():
    mut = lambda pn, s, i: L.factor(pn, s + 2, i)
    assert not loadings_are_pit(mut, make(), 150, 3)


def test_c_p_u_of_day_d_unchanged_by_corrupting_future():
    pn = make(1)
    s, i = 150, 7
    a, b = D.session_row(pn, s, i), D.session_row(corrupt_from(pn, s + 1), s, i)
    assert all(a[k] == b[k] for k in ("c", "p", "u", "n_cov"))


def test_window_is_exactly_120_sessions_strictly_before_d():
    """Порча сессии d − 121 не меняет нагрузки; порча сессии d − 1 — меняет."""
    pn = make(2)
    s, i = 160, 4
    base = L.factor(pn, s, i)

    def with_garbage(row):
        R = pn.R.copy()
        R[row] = 7 * np.random.default_rng(5).normal(size=R[row].shape)
        return L.factor(L.Panel(pn.dates, R, pn.nb, pn.rvo, pn.tickers), s, i)
    assert same(base, with_garbage(s - 121)) and not same(base, with_garbage(s - 120)) and not same(base, with_garbage(s - 1))


def test_own_ticker_not_in_its_factor():
    """Бумага i не входит в фактор: порча её истории не меняет нагрузки остальных 16 и множество oth; β меняется."""
    pn = make(3)
    s, i = 150, 6
    a = L.factor(pn, s, i)
    R = pn.R.copy()
    R[:, :, i] = 5 * np.random.default_rng(6).normal(size=R[:, :, i].shape)
    b = L.factor(L.Panel(pn.dates, R, pn.nb, pn.rvo, pn.tickers), s, i)
    assert len(a["oth"]) == 16 and i not in a["oth"]
    assert np.array_equal(a["sig"], b["sig"]) and np.array_equal(a["W"], b["W"]) and a["beta"] != b["beta"]


def test_mutant_own_ticker_in_factor_is_caught(monkeypatch):
    pn = make(3)
    s, i = 150, 6
    monkeypatch.setattr(L.Panel, "others", lambda self, j: np.arange(len(self.tickers)))
    a = L.factor(pn, s, i)
    R = pn.R.copy()
    R[:, :, i] = 5 * np.random.default_rng(6).normal(size=R[:, :, i].shape)
    b = L.factor(L.Panel(pn.dates, R, pn.nb, pn.rvo, pn.tickers), s, i)
    assert i in a["oth"] and not np.array_equal(a["sig"], b["sig"])


def _sh_frame(c, p, n=60):
    return pd.DataFrame(dict(date=pd.bdate_range("2019-01-01", periods=n), ticker="A", c=c, p=p, ok=True))


def test_shares_known_answer_and_clip():
    df = D.shares(_sh_frame(np.full(60, 1.0), np.full(60, 3.0)))
    assert df["s_c"].iloc[21:].eq(0.25).all() and df["s_c"].iloc[:21].isna().all()
    assert D.shares(_sh_frame(np.zeros(60), np.ones(60)))["s_c"].iloc[30] == 0.01
    assert D.shares(_sh_frame(np.ones(60), np.zeros(60)))["s_c"].iloc[30] == 0.99


def test_shares_window_ends_at_d_and_ignores_future():
    rng = np.random.default_rng(0)
    c, p = rng.random(60), rng.random(60)
    a = D.shares(_sh_frame(c, p))
    c2, p2 = c.copy(), p.copy()
    c2[41:], p2[41:] = 100.0, 0.0   # будущее для строки 40
    b = D.shares(_sh_frame(c2, p2))
    assert a["s_c"].iloc[40] == b["s_c"].iloc[40] and a["c_bar"].iloc[40] == b["c_bar"].iloc[40]
    assert a["s_c"].iloc[41] != b["s_c"].iloc[41]
    assert a["s_c"].iloc[40] == pytest.approx(c[19:41].sum() / (c[19:41].sum() + p[19:41].sum()))


def test_mutant_share_window_with_day_d_plus_1_is_caught(monkeypatch):
    """Мутант: окно ŝ_c сдвинуто на день вперёд (d − 20…d + 1) — известный ответ и PIT ломаются."""
    rng = np.random.default_rng(1)
    c, p = rng.random(60), rng.random(60)
    honest = D.shares(_sh_frame(c, p))["s_c"].iloc[40]
    mut = (c[20:42].sum() / (c[20:42].sum() + p[20:42].sum()))
    assert honest != pytest.approx(mut)
    assert honest == pytest.approx(c[19:41].sum() / (c[19:41].sum() + p[19:41].sum()))


def test_gate51_few_others_share():
    pn = make(4)
    nb = pn.nb.copy()
    nb[150:160, 1:7] = 10       # у остальных бумаг на этих сессиях нет полного дня
    df = D.decompose(L.Panel(pn.dates, pn.R, nb, pn.rvo, pn.tickers), tickers=[TK[0]], sessions=range(140, 170))
    assert D.gate51(df)["share_few"] == pytest.approx(10 / 30)


def test_real_bars_respect_dev_boundary_and_grid():
    dates, R, nb, rvo = L.ticker_days("SBER", L.END["dev"])
    assert dates.max() <= L.END["dev"] and dates.min().year >= 2013
    assert R.shape == (len(dates), L.SLOTS) and (nb >= L.MIN_BARS).all() and (pd.DatetimeIndex(dates).dayofweek < 5).all()
    assert np.isfinite(rvo).all() and (np.isfinite(R).sum(1) == nb).all()


def test_build_panel_union_calendar_and_missing_rows():
    d1, d2 = pd.bdate_range("2020-01-01", periods=3), pd.bdate_range("2020-01-02", periods=3)
    per = {"A": (d1, np.ones((3, K)), np.full(3, 53), np.ones(3)), "B": (d2, np.ones((3, K)), np.full(3, 53), np.ones(3))}
    pn = L.build_panel(per, ("A", "B"))
    assert len(pn.dates) == 4 and pn.nb[0, 1] == 0 and np.isnan(pn.R[0, :, 1]).all() and np.isnan(pn.rvo[3, 0])
