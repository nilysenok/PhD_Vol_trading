"""K7-5b (лист Р5-C7B): тождество c + p + u = RV (Г5.1), известный ответ однофакторного рынка и мутанты разложения."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c7 import cp_decomp as D
from models_v2.gl3v.t4c7 import cp_load as L

P, S, K = 17, 220, L.SLOTS
TK = tuple(f"T{i:02d}" for i in range(P))


def make(seed=0, s_e=0.3, miss=0.02, s_night=0.5, thin=False):
    """Однофакторный рынок: r_ik = b_i f_k + s_e e_ik; NaN-бары; RV_О = Σ r² + ночь² + вечер² (известные куски)."""
    rng = np.random.default_rng(seed)
    b = np.linspace(0.5, 1.5, P)
    f = rng.normal(size=(S, K)) * (1 + 0.5 * np.sin(np.arange(S) / 9))[:, None]
    R = b[None, None, :] * f[:, :, None] + s_e * rng.normal(size=(S, K, P))
    R[rng.random(R.shape) < miss] = np.nan
    if thin:
        R[:, [5, 20], 5:] = np.nan   # слоты, где у фактора < 8 бумаг: бары бумаг 0…4 не покрыты
    night, eve = s_night * rng.normal(size=(S, P)), 0.4 * rng.normal(size=(S, P))
    rvo = np.nansum(R ** 2, axis=1) + night ** 2 + eve ** 2
    nb = np.isfinite(R).sum(1)
    pn = L.Panel(pd.bdate_range("2018-01-01", periods=S), R, nb, rvo, TK)
    return pn, b, f, night ** 2 + eve ** 2


def test_identity_on_synthetic_and_rows_ok():
    pn, *_ = make()
    df = D.decompose(pn, tickers=TK[:4], sessions=range(100, 160))
    g = D.gate51(df)
    assert g["n_ok"] == len(df) and g["max_rel"] < 1e-12


def test_u_known_answer_night_plus_cross_plus_uncovered():
    """u = (ночь + вечер) + перекрёстный член + непокрытые бары: сверка с независимой формулой из известных кусков."""
    pn, _, _, ne = make(seed=1)
    s, i = 130, 5
    fc = L.factor(pn, s, i)
    f = L.day_factor(pn, s, fc)
    r = pn.R[s, :, i]
    cov = np.isfinite(r) & np.isfinite(f)
    fit = fc["beta"] * f[cov]
    want_u = ne[s, i] + 2 * np.sum(fit * (r[cov] - fit)) + np.sum(r[np.isfinite(r) & ~cov] ** 2)
    row = D.session_row(pn, s, i)
    assert row["ok"] and abs(row["u"] - want_u) < 1e-12 and abs(row["c"] - np.sum(fit ** 2)) < 1e-12


@pytest.mark.parametrize("what", ["cross", "unc", "night"])
def test_mutant_u_without_a_part_breaks_identity(monkeypatch, what):
    """Мутант: из u выброшен перекрёстный член / непокрытые бары / ночь+вечер — тождество Г5.1 обязано сломаться."""
    pn, *_ = make(seed=2, miss=0.05, thin=True)
    honest = D.parts

    def mut(r, f, beta, rvo):
        q = honest(r, f, beta, rvo)
        ok = np.isfinite(r)
        cov = ok & np.isfinite(f)
        fit = beta * f[cov]
        part = dict(cross=float(2 * np.sum(fit * (r[cov] - fit))), unc=float(np.sum(r[ok & ~cov] ** 2)),
                    night=float(rvo - np.sum(r[ok] ** 2)))[what]
        return {**q, "u": q["u"] - part}
    monkeypatch.setattr(D, "parts", mut)
    df = D.decompose(pn, tickers=TK[:3], sessions=range(100, 140))
    assert D.gate51(df)["max_rel"] > 1e-6


def test_mutant_dropped_bar_changes_u_known_answer():
    """Выброшенный бар (NaN при нетронутой RV_О) уходит в u: тождество цело, но u ≠ известному ответу."""
    pn, _, _, ne = make(seed=3, miss=0.0)
    s, i = 140, 2
    honest = D.session_row(pn, s, i)
    R2 = pn.R.copy()
    R2[s, 10, i] = np.nan
    bad = D.session_row(L.Panel(pn.dates, R2, pn.nb, pn.rvo, pn.tickers), s, i)
    assert abs(bad["c"] + bad["p"] + bad["u"] - pn.rvo[s, i]) < 1e-12
    assert abs(bad["u"] - honest["u"]) > 1e-3 or abs(bad["c"] - honest["c"]) > 1e-3


def test_one_factor_market_is_recovered():
    """Известный ответ: доля c в c + p ≈ b²σf²/(b²σf² + σe²); c ≈ (b f)² по дням; u ≈ ночь + вечер."""
    pn, b, f, ne = make(seed=4, s_e=0.3, miss=0.0)
    i, ss = 12, range(120, 200)
    df = D.decompose(pn, tickers=[TK[i]], sessions=ss).reset_index(drop=True)
    true_c = np.array([np.sum((b[i] * f[s]) ** 2) for s in ss])
    assert np.median(df["c"] / true_c) == pytest.approx(1.0, abs=0.05)
    assert np.corrcoef(df["c"], true_c)[0, 1] > 0.99
    share = df["c"].sum() / (df["c"].sum() + df["p"].sum())
    assert share == pytest.approx(true_c.sum() / (true_c.sum() + 53 * 0.3 ** 2 * len(ss)), abs=0.02)
    resid = df["u"].to_numpy() - ne[list(ss), i]
    assert np.abs(resid).mean() < 0.05 * df["rv"].mean()


def test_no_history_gives_nan_row():
    pn, *_ = make()
    row = D.session_row(pn, 30, 0)
    assert not row["ok"] and np.isnan(row["c"]) and np.isnan(row["u"])


def test_short_session_gives_nan_row():
    pn, *_ = make()
    nb = pn.nb.copy()
    nb[150, 4] = 41
    row = D.session_row(L.Panel(pn.dates, pn.R, nb, pn.rvo, pn.tickers), 150, 4)
    assert not row["ok"]
