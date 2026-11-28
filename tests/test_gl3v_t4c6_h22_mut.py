"""Р5-C6H22: мутанты № 1–12 карточки C6_CARD_h22 (разд. 5). Каждый: детектор проходит на честном коде и падает (AssertionError) на подложенной ошибке.

Мутант № 12 (ступень исполнена без «да» на K1) не применим — K1 в этом листе не делается; применима половина «при невыполненном условии Р-Г5».
"""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4 import c1_fit as F
from models_v2.gl3v.t4c5 import h22_core as CORE
from models_v2.gl3v.t4c6 import h22_lvl as L, h22_sb as SB, h22_syn as W

_LEVEL, _STD_U, _SHIFT, _SIG = L.level_own, SB.std_u, SB.shift_b, SB.signal


def _caught(det, name, mutant, monkeypatch, mod):
    det()                                           # честный код проходит
    monkeypatch.setattr(mod, name, mutant)
    with pytest.raises(AssertionError):
        det()


@functools.lru_cache(maxsize=None)
def _noise():
    fr, lf = W.world(n_days=1100, dyn=0.0, nz=1.0, seed=3)
    return fr, lf, W.monthly_steps(fr), W.monthly_steps(fr, closed_only=False)


@functools.lru_cache(maxsize=None)
def _sbw():
    fr0, lf = W.alt_world(n_days=1100, seed=7)
    fr = W.with_shift(fr0, 400, 0.5, 150)
    return fr, lf, W.monthly_steps(fr, closed_only=False), W.tp_calendar(fr)


def _sb_inputs(fr):
    al = SB.alarms(SB.mkt_level(L.rv_obs(fr)))
    return SB.signal(fr["date"].to_numpy("datetime64[ns]"), al)


# № 1, 2: Ȳ с парами t⁺ > d; по всей выборке; блочно переставленный ряд
def _det_level_pit():
    fr, *_ = _noise()
    D = pd.Timestamp("2021-06-01")
    bad = fr.assign(y=np.where((fr["tp"] > D).to_numpy(), fr["y"] * 50.0, fr["y"]))
    a, b = L.level_own(fr, L.rv_obs(fr)), L.level_own(bad, L.rv_obs(bad))
    m = (fr["date"] <= D).to_numpy()
    assert np.isfinite(a[m]).any() and np.array_equal(a[m], b[m], equal_nan=True)


def _lvl_ahead(fr, obs):
    return _LEVEL(fr.assign(date=fr["date"] + pd.Timedelta(days=30)), obs)


def _lvl_whole(fr, obs):
    return fr["ticker"].map(obs.groupby("ticker")["y"].mean()).to_numpy(float)


def _lvl_perm_blocks(fr, obs):
    o = obs.copy()
    for tk, ix in o.groupby("ticker").indices.items():
        ch = [ix[i:i + 22] for i in range(0, len(ix), 22)]
        o.iloc[ix, o.columns.get_loc("y")] = o["y"].to_numpy()[np.concatenate([ch[k] for k in np.random.default_rng(1).permutation(len(ch))])]
    return _LEVEL(fr, o)


@pytest.mark.parametrize("mut", [_lvl_ahead, _lvl_whole, _lvl_perm_blocks])
def test_m1_m2_level_with_future_pairs_whole_sample_or_permuted_caught(monkeypatch, mut):
    _caught(_det_level_pit, "level_own", mut, monkeypatch, L)


# № 3: ln Ȳ = среднее ln y вместо ln среднего y
def _det_arith(monkeypatch=None):
    t = pd.bdate_range("2020-01-01", periods=4)
    fr = pd.DataFrame({"date": t, "ticker": "A", "y": [1.0, 9.0, 1.0, 9.0], "tp": t})
    old, L.MIN_Y = L.MIN_Y, 2
    try:
        got = L.level_own(fr, L.rv_obs(fr))
    finally:
        L.MIN_Y = old
    assert np.allclose(got[1:], [5.0, 11 / 3, 5.0])


def _lvl_geo(fr, obs):
    return np.exp(_LEVEL(fr, obs.assign(y=np.log(obs["y"]))))


def test_m3_mean_of_ln_instead_of_ln_of_mean_caught(monkeypatch):
    _caught(_det_arith, "level_own", _lvl_geo, monkeypatch, L)


# № 4: ZYpool с собственной бумагой как пулом
def _det_pool():
    fr, *_ = _noise()
    obs = L.rv_obs(fr)
    own = L.level_own(fr, obs)
    pool = L.level_pool(fr, obs, own)
    last = (fr["date"] == fr["date"].max()).to_numpy()
    assert np.ptp(pool[last]) == 0.0 and np.ptp(own[last]) > 0.5


def test_m4_pool_is_own_ticker_caught(monkeypatch):
    _caught(_det_pool, "level_pool", lambda fr, obs, own: own.copy(), monkeypatch, L)


# № 5: w и ψ по парам «закрыто + 1» (обучение без фильтра t⁺ ≤ начала месяца)
def _det_zy_closed():
    fr, lf, _, st = _noise()
    k = len(st) - 3
    S0 = fr["date"].iloc[st[k].test].min()
    bad = fr.assign(y=np.where((fr["tp"] > S0).to_numpy(), fr["y"] * 50.0, fr["y"]))
    a = L.zy_walk(fr, st, lf, L.level_own(fr, L.rv_obs(fr)))[1][k]["w"]
    b = L.zy_walk(bad, st, lf, L.level_own(bad, L.rv_obs(bad)))[1][k]["w"]
    assert a > 0.5 and a == b


def _det_sb_closed():
    fr, lf, st, cal = _sbw()
    k = next(i for i, s in enumerate(st) if fr["date"].iloc[s.test].min() >= cal[520])
    S0 = fr["date"].iloc[st[k].test].min()
    bad = fr.assign(y=np.where((fr["tp"] > S0).to_numpy(), fr["y"] * np.exp(-8.0), fr["y"]))
    b = _sb_inputs(fr)
    a = SB.sb_walk(fr, st, lf, b)[1][k]["psi"]
    assert a > 0.3 and a == SB.sb_walk(bad, st, lf, b)[1][k]["psi"]


@pytest.mark.parametrize("det", [_det_zy_closed, _det_sb_closed])
def test_m5_closed_plus_one_in_w_or_psi_caught(monkeypatch, det):
    _caught(det, "closed", lambda fr, tr, te: tr, monkeypatch, CORE)


# № 6: μ, s CUSUM по всей выборке или с днём t
def _det_u():
    m = np.array([1.0, 2.0, 3.0, 10.0])
    u = SB.std_u(m, min_s=2)
    assert np.isclose(u[3], 8.0) and np.isclose(u[2], 1.5 / np.sqrt(0.5))
    z = np.sin(np.arange(400) / 7.0)
    a, b = SB.std_u(z), SB.std_u(np.where(np.arange(400) >= 300, z + 5.0, z))
    assert np.array_equal(a[:300], b[:300], equal_nan=True)


def _u_whole(m, min_s=SB.MIN_SESS):
    u = (m - m.mean()) / m.std(ddof=1)
    return np.where(np.arange(len(m)) >= min_s, u, np.nan)


def _u_with_t(m, min_s=SB.MIN_SESS):
    u = np.full(len(m), np.nan)
    for j in range(min_s, len(m)):
        u[j] = (m[j] - m[:j + 1].mean()) / m[:j + 1].std(ddof=1)
    return u


@pytest.mark.parametrize("mut", [_u_whole, _u_with_t])
def test_m6_mu_s_whole_sample_or_with_day_t_caught(monkeypatch, mut):
    _caught(_det_u, "std_u", mut, monkeypatch, SB)


# № 7: b_d по тревоге дня d + 1 / окно включает будущие тревоги
def _det_signal():
    al = pd.Series(np.zeros(400, bool), index=pd.bdate_range("2010-01-04", periods=400))
    al.iloc[100] = True
    d = al.index.to_numpy("datetime64[ns]")
    b = SB.signal(d, al)
    assert b[99] == 0 and b[100] == 1 and b[165] == 1 and b[166] == 0
    al2 = al.copy()
    al2.iloc[300] = True
    assert np.array_equal(SB.signal(d, al2)[:300], b[:300])


def _sig_next(dates, al, win=SB.WIN):
    pos = np.minimum(np.searchsorted(al.index.to_numpy("datetime64[ns]"), dates, side="right") + 1, len(al))
    cs = np.r_[0, np.cumsum(al.to_numpy(int))]
    return (cs[pos] - cs[np.maximum(pos - win, 0)] > 0).astype(int)


def _sig_forward(dates, al, win=SB.WIN):
    pos = np.searchsorted(al.index.to_numpy("datetime64[ns]"), dates, side="right")
    cs = np.r_[0, np.cumsum(al.to_numpy(int))]
    return (cs[np.minimum(pos + win, len(al))] - cs[np.maximum(pos - 1, 0)] > 0).astype(int)


@pytest.mark.parametrize("mut", [_sig_next, _sig_forward])
def test_m7_signal_from_next_day_or_future_window_caught(monkeypatch, mut):
    _caught(_det_signal, "signal", mut, monkeypatch, SB)


# № 8: m_t с бумагой без наблюдения дня t (ffill)
def _det_mkt():
    t = pd.bdate_range("2020-01-01", periods=8)
    rows = [(f"T{i:02d}", d, float(np.exp(i + 0.1 * k))) for i in range(14) for k, d in enumerate(t) if not (k == 6 and i >= 11)]
    m = SB.mkt_level(pd.DataFrame(rows, columns=["ticker", "t", "y"]))
    assert t[6] not in m.index and len(m) == 3


def _mkt_ffill(obs):
    lw = np.log(obs.pivot(index="t", columns="ticker", values="y").ffill().rolling(SB.RVW).mean())
    return lw.mean(axis=1)[lw.notna().sum(axis=1) >= SB.MIN_TICK].dropna()


def test_m8_ffill_of_missing_ticker_caught(monkeypatch):
    _caught(_det_mkt, "mkt_level", _mkt_ffill, monkeypatch, SB)


# № 9: константы k, порог, окно, минимумы изменены после Р-Г5
def _det_const():
    assert (SB.K_CUSUM, SB.H_ALARM, SB.WIN, SB.MIN_SESS, SB.MIN_TICK, SB.RVW, SB.MIN_ROWS, SB.MIN_B) == (0.5, 5.0, 66, 250, 12, 5, 500, 250)
    assert SB.PSI_MAX == np.log(2.0)
    assert SB.cusum.__defaults__ == (0.5, 5.0) and SB.signal.__defaults__ == (66,)      # значения по умолчанию, зашитые при определении функций


@pytest.mark.parametrize("name,val", [("K_CUSUM", 0.6), ("H_ALARM", 4.0), ("WIN", 60), ("MIN_SESS", 200), ("MIN_TICK", 10), ("MIN_ROWS", 100), ("PSI_MAX", 1.0)])
def test_m9_constants_changed_caught(monkeypatch, name, val):
    _caught(_det_const, name, val, monkeypatch, SB)


def test_m9_defaults_changed_caught(monkeypatch):
    _det_const()
    monkeypatch.setattr(SB.cusum, "__defaults__", (0.6, 5.0))
    with pytest.raises(AssertionError):
        _det_const()


# № 10: сдвиг SBp через np.roll или на 251
def _det_shift():
    n = 400
    fr = pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=n), "ticker": "A"})
    v = np.zeros(n, int)
    v[[3, n - 1]] = 1
    sh = SB.shift_b(fr, v)
    assert (sh[:252] == 0).all() and np.flatnonzero(sh).tolist() == [255]


def _shift_roll(fr, b, k=SB.SHIFT):
    d, u, pos = SB._calendar(fr)
    return np.roll(pd.Series(b).groupby(d).first().reindex(u).to_numpy(int), k)[pos]


@pytest.mark.parametrize("mut", [_shift_roll, lambda fr, b, k=SB.SHIFT: _SHIFT(fr, b, 251)])
def test_m10_shift_with_roll_or_251_caught(monkeypatch, mut):
    _caught(_det_shift, "shift_b", mut, monkeypatch, SB)


# № 11: |ψ| без ограничения ln 2
def _det_clip():
    y = np.exp(np.linspace(-1, 1, 50))
    assert abs(SB.fit_psi(y, np.log(y) - 3.0)) <= SB.PSI_MAX + 1e-15 and abs(SB.fit_psi(y, np.log(y) + 3.0)) <= SB.PSI_MAX + 1e-15
    fr, lf, st, cal = _sbw()
    b = _sb_inputs(fr)
    assert max(abs(r["psi"]) for r in SB.sb_walk(fr, st, lf - 3.0, b)[1]) <= SB.PSI_MAX + 1e-15


def test_m11_psi_without_ln2_bound_caught(monkeypatch):
    _caught(_det_clip, "fit_psi", lambda y, lf: float(F.level_l1(y, lf)), monkeypatch, SB)


# № 12: ступень исполнена при невыполненном условии Р-Г5 (строк с b = 1 < 500)
def _det_cond():
    fr, lf, st, cal = _sbw()
    b = np.zeros(len(fr), int)
    b[:100] = 1
    try:
        SB.sb_walk(fr, st, lf, b)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_m12_executed_when_condition_false_caught(monkeypatch):
    _caught(_det_cond, "condition", lambda b: (int(np.sum(b == 1)), True), monkeypatch, SB)
