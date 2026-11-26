"""T1-T: оценка К5 (fit): метки бумаг, вложения (М-19), γ сжатия (М-14), известный ответ МНК."""
from __future__ import annotations

import numpy as np
import pytest

from tests.gl3v_t1_helpers import caught, mutant, real

TK = np.array(sorted(["A", "B", "C", "D", "E", "F"]))


def _data(slope_sd: float, noise: float, seed: int = 0, n: int = 300):
    rng = np.random.default_rng(seed)
    X, y, tk = [], [], []
    for k, t in enumerate(TK):
        x = rng.normal(size=(n, 2))
        b = np.array([1.0, -0.5]) + slope_sd * rng.normal(size=2)
        y.append(x @ b + 0.7 * k + noise * rng.normal(size=n))
        X.append(x)
        tk += [t] * n
    return np.vstack(X), np.concatenate(y), np.array(tk)


def check_labels(F) -> None:
    """Без шума: fe (общие наклоны, свой свободный член) и tick (свои наклоны) воспроизводят цель; метки бумаг не перепутаны."""
    X, y, tk = _data(0.0, 0.0)
    for het in ("fe", "tick"):
        pr = F.predict(F.fit(X, y, tk, het), X, tk)
        assert np.allclose(pr, y, atol=1e-8), f"{het}: прогноз бумаги не совпал с её целью (метки перепутаны?)"
    X, y, tk = _data(0.4, 0.0)
    assert np.allclose(F.predict(F.fit(X, y, tk, "tick"), X, tk), y, atol=1e-8), "tick: свои наклоны у каждой бумаги"


def check_pool_known(F) -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(5000, 3))
    y = X @ np.array([0.5, -0.3, 0.2]) + 1.0 + rng.normal(0, 0.1, 5000)
    c, ic = F.ols(X, y)
    assert np.allclose(c, [0.5, -0.3, 0.2], atol=0.01) and abs(ic - 1.0) < 0.01
    w = np.ones(5000)
    assert np.allclose(F.ols(X, y, w)[0], c) and abs(F.ols(X, y, w)[1] - ic) < 1e-12, "единичные веса = МНК"


def check_gamma_known(F) -> None:
    """Известный ответ eb_gamma: одинаковые β_i при v>0 ⇒ τ² < 0 ⇒ γ = 0 (не отрицательное); разные β ⇒ γ = τ²/(τ²+v)."""
    v = np.array([0.02, 0.03, 0.04])
    pt = {t: (np.array([1.0]), 2.0, 1.0, np.array([v[i], v[i]])) for i, t in enumerate("XYZ")}
    ts, B, gam = F.eb_gamma(pt)
    assert ts == ["X", "Y", "Z"] and np.all(gam == 0.0), "γ ≥ 0: при τ² < 0 сжатие полное (γ = 0)"
    b = [0.0, 1.0, 5.0]
    pt = {t: (np.array([b[i]]), 0.0, 1.0, np.array([0.1, 0.1])) for i, t in enumerate("XYZ")}
    _, B, gam = F.eb_gamma(pt)
    tau2 = ((np.array(b) - np.mean(b)) ** 2).sum() / 2 - 0.1
    assert np.allclose(gam[:, 0], tau2 / (tau2 + 0.1)) and 0 < gam[0, 0] < 1, "γ = τ²/(τ²+v), τ² по m−1"


def check_nest_gamma(F) -> None:
    """М-14, М-19: γ=0 даёт пул побитно; γ=1 даёт tick; реальное сжатие отличается от пула и от tick."""
    X, y, tk = _data(0.4, 1.0)
    pool = F.predict(F.fit(X, y, tk, "pool"), X, tk)
    eb = F.predict(F.fit(X, y, tk, "eb"), X, tk)
    tick = F.predict(F.fit(X, y, tk, "tick"), X, tk)
    assert np.array_equal(F.predict(F.fit(X, y, tk, "eb", gamma_scale=0.0), X, tk), pool), "γ = 0 ≠ пул побитно"
    assert np.allclose(F.predict(F.fit(X, y, tk, "eb", gamma_scale=1.0), X, tk), eb)
    assert np.abs(eb - pool).max() > 1e-6, "К5c ≡ пул (γ ≡ 0)"
    assert np.abs(eb - tick).max() > 1e-6, "К5c ≡ К5b (γ ≡ 1)"


def check_unknown_ticker(F) -> None:
    X, y, tk = _data(0.0, 0.0)
    mod = F.fit(X, y, tk, "fe")
    assert np.allclose(F.predict(mod, X[:5], np.array(["NEW"] * 5)), F.pred(*mod["pool"], X[:5])), "новая бумага — пул"


CHECKS = [check_labels, check_pool_known, check_gamma_known, check_nest_gamma, check_unknown_ticker]


@pytest.mark.parametrize("chk", CHECKS, ids=[c.__name__ for c in CHECKS])
def test_fit_honest(chk):
    chk(real("fit"))


MUT = [
    ("fe_labels_reversed", (("enumerate(ts)}", "enumerate(ts[::-1])}"),), (check_labels,)),
    ("tick_labels_swapped", (("mod[\"t\"] = {t: (v[0], v[1]) for t, v in pt.items()}",
                              "mod[\"t\"] = dict(zip(sorted(pt, reverse=True), [(v[0], v[1]) for v in pt.values()]))"),), (check_labels,)),
    # каждая из двух нижних границ по отдельности — эквивалентный мутант (вторая её дублирует); без обеих γ < 0
    ("tau2_and_gamma_no_floor", (("tau2 = np.maximum(0.0, ((B - B.mean(0)) ** 2).sum(0) / (m - 1) - V.sum(0) / m)",
                                  "tau2 = ((B - B.mean(0)) ** 2).sum(0) / (m - 1) - V.sum(0) / m"),
                                 ("gam = np.maximum(0.0, tau2 / np.where(tau2 + V > 0, tau2 + V, 1.0))",
                                  "gam = tau2 / np.where(tau2 + V > 0, tau2 + V, 1.0)")), (check_gamma_known,)),
    ("tau2_divisor_m", (("/ (m - 1) - V.sum(0) / m", "/ m - V.sum(0) / m"),), (check_gamma_known,)),
    ("gamma_all_ones", (("gam = np.maximum(0.0, tau2 / np.where(tau2 + V > 0, tau2 + V, 1.0))", "gam = np.ones_like(V)"),),
     (check_nest_gamma,)),
    ("gamma_all_zeros", (("gam = np.maximum(0.0, tau2 / np.where(tau2 + V > 0, tau2 + V, 1.0))", "gam = np.zeros_like(V)"),),
     (check_nest_gamma,)),
    ("gamma_scale_ignored", (("b = P + gamma_scale * gam[j] * (B[j] - P)", "b = P + gam[j] * (B[j] - P)"),), (check_nest_gamma,)),
    ("unknown_ticker_no_pool", (("    out = pred(*mod[\"pool\"], X)\n    for t, (c, i)", "    out = np.zeros(len(X))\n    for t, (c, i)"),),
     (check_unknown_ticker,)),
]


@pytest.mark.parametrize("tag,repl,chks", MUT, ids=[m[0] for m in MUT])
def test_fit_mutants_caught(tag, repl, chks):
    F = mutant("fit", *repl, tag=tag)
    for c in chks:
        assert caught(c, F), f"мутант {tag} не пойман {c.__name__}"
