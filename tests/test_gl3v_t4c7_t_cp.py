"""Тестировщик C7, лист T: фактор «PC1 остальных 16» и разложение c, p, u (`cp_load`, `cp_decomp`). Мутанты карточки h5: № 6 (нагрузки по окну ≤ d или с d + 1), № 7 (бумага в своём факторе),
№ 8 (u отброшена: c + p ≠ RV, тождество Г5.1; п. «β = 1, одинаковые бумаги ⇒ p ≡ 0»; класс № 113)."""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd
import pytest

import test_gl3v_t4c7_t_mut as MU
from models_v2.gl3v.t4c7 import cp_decomp as D
from models_v2.gl3v.t4c7 import cp_load as L

P, S, K = 17, 220, L.SLOTS
TK = tuple(f"T{i:02d}" for i in range(P))
S0, I0 = 150, 3


@functools.lru_cache(maxsize=None)
def make():
    rng = np.random.default_rng(4)
    b = np.linspace(0.5, 1.5, P)
    f = rng.normal(size=(S, K))
    R = b[None, None, :] * f[:, :, None] + 0.3 * rng.normal(size=(S, K, P))
    R[rng.random(R.shape) < 0.02] = np.nan
    rvo = np.nansum(R ** 2, axis=1) + 0.25 * rng.random((S, P))
    return L.Panel(pd.bdate_range("2018-01-01", periods=S), R, np.isfinite(R).sum(1), rvo, TK)


def edited(pn, sessions=None, ticker=None):
    """Копия панели с мусором в сессиях `sessions` (и, если задана, только у бумаги `ticker`)."""
    R = pn.R.copy()
    rng = np.random.default_rng(77)
    for s in ([] if sessions is None else sessions):
        if ticker is None:
            R[s] = 10 * rng.normal(size=R[s].shape)
        else:
            R[s, :, ticker] = 10 * rng.normal(size=K)
    return L.Panel(pn.dates, R, pn.nb, pn.rvo, pn.tickers)


def same(a, b):
    return a["beta"] == b["beta"] and np.array_equal(a["sig"], b["sig"], equal_nan=True) and np.array_equal(a["W"], b["W"])


def window_check():
    pn = make()
    base = L.factor(pn, S0, I0)
    assert same(base, L.factor(edited(pn, [S0]), S0, I0)), "нагрузки видят день d"
    assert same(base, L.factor(edited(pn, [S0 + 1, S0 + 2]), S0, I0)), "нагрузки видят день d + 1"
    assert not same(base, L.factor(edited(pn, [S0 - 1]), S0, I0))                   # последняя сессия окна — d − 1 — входит
    assert not same(base, L.factor(edited(pn, [S0 - 120]), S0, I0))                 # окно ровно 120 сессий: самая ранняя — d − 120
    assert same(base, L.factor(edited(pn, [S0 - 121]), S0, I0))


def test_t20_loadings_window_120_sessions_strictly_before_d_h5_n6():
    """Мутанты: нагрузки PC1 по окну ≤ d; по окну с d + 1; окно 121 сессия."""
    both = lambda hi: [("pn.R[lo:s][", f"pn.R[lo:s + {hi}]["), ("pn.R[lo:s, :, i]", f"pn.R[lo:s + {hi}, :, i]")]  # noqa: E731
    MU.caught(window_check, (L, "factor", *both(1)))
    MU.caught(window_check, (L, "factor", *both(2)))
    MU.caught(window_check, (L, "factor", ("max(0, s - W_SESS)", "max(0, s - W_SESS - 1)")))


def own_check():
    pn = make()
    fc = L.factor(pn, S0, I0)
    assert I0 not in fc["oth"] and len(fc["oth"]) == P - 1
    own = edited(pn, range(S0 - 120, S0), ticker=I0)                                 # портим только бумагу i в окне
    f2 = L.factor(own, S0, I0)
    assert np.array_equal(fc["sig"], f2["sig"], equal_nan=True) and np.array_equal(fc["W"], f2["W"])    # её данные в нагрузках не участвуют
    assert fc["beta"] != f2["beta"]                                                  # а β — по её доходностям — меняется


def test_t21_own_ticker_not_in_its_factor_h5_n7():
    """Мутант: бумага i входит в свой фактор (в `Panel.others` не исключена)."""
    MU.caught(own_check, (L.Panel, "others", ("if j != i", "")))


def rng_case(seed):
    rng = np.random.default_rng(seed)
    r, f = rng.normal(size=53), rng.normal(size=53)
    r[rng.random(53) < 0.1], f[rng.random(53) < 0.15] = np.nan, np.nan
    return r, f, 0.7 + 0.3 * rng.random(), float(np.nansum(r ** 2)) + 0.4 * rng.random()


def identity_check():
    for seed in range(6):
        r, f, beta, rvo = rng_case(seed)
        q = D.parts(r, f, beta, rvo)
        assert q["c"] + q["p"] + q["u"] == pytest.approx(rvo, abs=1e-12, rel=1e-12), f"c + p + u ≠ RV (seed {seed})"   # тождество Г5.1
    f = np.random.default_rng(9).normal(size=53)
    q = D.parts(f.copy(), f, 1.0, float(np.sum(f ** 2)))                           # β = 1, бумага = фактор: p ≡ 0, u = 0
    assert abs(q["p"]) < 1e-12 and q["c"] == pytest.approx(np.sum(f ** 2)) and abs(q["u"]) < 1e-12
    pn = make()
    df = D.decompose(pn, tickers=[TK[3], TK[9]], sessions=range(S0, S0 + 5))        # тождество на боевом пути разложения сессий
    ok = df[df["ok"]]
    assert len(ok) > 0 and ok["ident_rel"].max() < 1e-12


def test_t22_u_is_computed_directly_identity_c_p_u_equals_rv_h5_n8():
    """Мутанты: u отброшена; u без ночи и вечерних баров; u без перекрёстного члена; u без непокрытых баров."""
    u = "u=unc + cross + night"
    MU.caught(identity_check, (D, "parts", (u, "u=0.0")))
    MU.caught(identity_check, (D, "parts", (u, "u=unc + cross")))
    MU.caught(identity_check, (D, "parts", (u, "u=unc + night")))
    MU.caught(identity_check, (D, "parts", (u, "u=cross + night")))
