"""Тестировщик C7, лист T: окна признаков h5 / h22 (`feat_h5`, `feat_h22`, `cp_decomp.shares`). Мутанты карточек: h5 № 9, 10; h22 № 7. Ожидаемые окна считаются независимым циклом по сырой таблице."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import test_gl3v_t4c7_t_mut as MU
from models_v2.gl3v.t4c7 import cp_decomp as CD, feat_h22 as F22, feat_h5 as F5

N = 80
DATES = pd.bdate_range("2018-01-01", periods=N)
COLS = ("xD", "z2", "z3", "xWs")
CUT = 50                                                                               # строки с индексом > CUT — «будущее» для проверки PIT


def store(seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"ticker": "A", "date": DATES, **{c: rng.normal(size=N) for c in COLS}})
    d.loc[30:38, "xD"] = np.nan                                                        # окно h22 с < 15 значений → NaN
    return d


def tables(st, seed=1):
    rng = np.random.default_rng(seed)
    rv = pd.DataFrame({"ticker": "A", "date": DATES, "rv": rng.lognormal(size=N)})
    px = pd.DataFrame({"ticker": "A", "date": DATES, "px": 100 * np.exp(np.cumsum(0.01 * rng.normal(size=N)))})
    cp = pd.DataFrame({"ticker": "A", "date": DATES, "c": rng.lognormal(size=N), "p": rng.lognormal(size=N), "ok": True})
    return rv, px, cp


def window_mean(x, i, win, min_n):
    """Независимо: среднее x по строкам i−win+1…i (NaN пропускаются); строк < win или значений < min_n — NaN."""
    if i < win - 1:
        return np.nan
    w = x[i - win + 1: i + 1]
    w = w[np.isfinite(w)]
    return float(w.mean()) if len(w) >= min_n else np.nan


def exp_col(st, src, win, min_n):
    return np.array([window_mean(st[src].to_numpy(float), i, win, min_n) for i in range(N)])


def corrupt_future(st):
    return st.assign(**{c: np.where(np.arange(N) > CUT, 1e6, st[c]) for c in COLS})


def agg5_check():
    st = store()
    rv, px, cp = tables(st)
    sh = CD.shares(cp.assign(u=0.0, rv=1.0))
    B = F5.blocks5(st[["ticker", "date"]], st, rv, sh, px)
    for col, src in F5.AGG5.items():
        assert np.allclose(B[col].to_numpy(float), exp_col(st, src, 5, 3), equal_nan=True, rtol=0, atol=1e-12), f"AGG5 {col}: окно не d−4…d"
    B2 = F5.blocks5(st[["ticker", "date"]], corrupt_future(st), rv, sh, px)
    for col in F5.AGG5:
        assert np.array_equal(B[col].to_numpy(float)[:CUT + 1], B2[col].to_numpy(float)[:CUT + 1], equal_nan=True)   # будущее строки склада не входит


def agg22_check():
    st = store()
    rv, px, cp = tables(st)
    sh = CD.shares(cp.assign(u=0.0, rv=1.0))
    B = F22.blocks22(st[["ticker", "date"]], st, sh)
    for col, src in F22.AGG22.items():
        assert np.allclose(B[col].to_numpy(float), exp_col(st, src, 22, 15), equal_nan=True, rtol=0, atol=1e-12), f"ER22/ROB22 {col}: окно не d−21…d, min 15"
    assert np.isnan(B["er"].to_numpy(float)[30:39 + 7]).sum() > 0                      # окно с 9 пропусками подряд действительно отброшено
    B2 = F22.blocks22(st[["ticker", "date"]], corrupt_future(st), sh)
    for col in F22.AGG22:
        assert np.array_equal(B[col].to_numpy(float)[:CUT + 1], B2[col].to_numpy(float)[:CUT + 1], equal_nan=True)


FWD = ('return r.where(d.groupby("ticker", sort=False).cumcount() >= win - 1).reindex(d.index)',
       'return r.where(d.groupby("ticker", sort=False).cumcount() >= win - 1).reindex(d.index).groupby(d["ticker"]).shift(-1)')
LONG = ("rolling(win, min_periods=min_n)", "rolling(win + 1, min_periods=min_n)")


def test_t17_agg5_window_d_minus_4_to_d_h5_n10():
    """Мутанты: AGG5 по сессиям d − 3…d + 1 (окно со строкой будущего дня); окно длиннее; константы окна 5 → 4, мин. значений 3 → 5."""
    MU.caught(agg5_check, (F5, "roll_mean", FWD))
    MU.caught(agg5_check, (F5, "roll_mean", LONG))
    MU.caught(agg5_check, (F5, "WIN", ("=", 4)))
    MU.caught(agg5_check, (F5, "MIN_N", ("=", 5)))


def test_t18_slow_windows_22_sessions_ending_at_d_h22_n7():
    """Мутанты: ẽr^m, x̃Ws^m до d + 1; окно 22 → 21; минимум значений 15 → 10 (не отбрасывает окно с 9 пропусками)."""
    MU.caught(agg22_check, (F5, "roll_mean", FWD))
    MU.caught(agg22_check, (F22, "WIN", ("=", 21)))
    MU.caught(agg22_check, (F22, "MIN_N", ("=", 10)))


def shares_check():
    _, _, cp = tables(store())
    cp = cp.assign(ok=np.arange(N) != 40)                                              # одна неполная сессия: окна с ней — NaN
    out = CD.shares(cp.assign(u=0.0, rv=1.0)).reset_index(drop=True)
    c, p = cp["c"].where(cp["ok"]).to_numpy(), cp["p"].where(cp["ok"]).to_numpy()
    for i in range(N):
        w = slice(i - 21, i + 1)
        if i < 21 or np.isnan(c[w]).any():
            assert np.isnan(out["s_c"].iloc[i]) and np.isnan(out["c_bar"].iloc[i])
        else:
            assert out["c_bar"].iloc[i] == pytest.approx(c[w].mean()) and out["p_bar"].iloc[i] == pytest.approx(p[w].mean())
            assert out["s_c"].iloc[i] == pytest.approx(np.clip(c[w].sum() / (c[w].sum() + p[w].sum()), 0.01, 0.99))
    bad = cp.assign(c=np.where(np.arange(N) > CUT, 1e6, cp["c"]), p=np.where(np.arange(N) > CUT, 1e-6, cp["p"]))
    o2 = CD.shares(bad.assign(u=0.0, rv=1.0)).reset_index(drop=True)
    for col in ("c_bar", "p_bar", "s_c"):
        assert np.array_equal(out[col].to_numpy()[:CUT + 1], o2[col].to_numpy()[:CUT + 1], equal_nan=True)   # окно кончается днём d, будущее не входит


def test_t19_shares_window_ends_at_d_h5_n9():
    """Мутант: ŝ_c, c̄, p̄ по окну до d + 1 (суммы окна сдвинуты на строку вперёд); окно не 22 строки."""
    fwd = ("sc, sp = c.rolling(win, min_periods=win).sum(), p.rolling(win, min_periods=win).sum()",
           "sc, sp = c.rolling(win, min_periods=win).sum().shift(-1), p.rolling(win, min_periods=win).sum().shift(-1)")
    MU.caught(shares_check, (CD, "shares", fwd))
    MU.caught(shares_check, (CD, "shares", ("win: int = WIN_SHARE", "win: int = 21")))
