"""Р5-RPORT: PIT и мутанты процедуры R (классы № 99, 102, 174, 194/195). Каждый мутант подменяет функцию модуля и обязан уронить названный тест."""
from __future__ import annotations

import numpy as np
import pytest

from models_v2.gl3v.common import proc_r as PR
from models_v2.gl3v.common import proc_r_loss as PL


def make(n=1800, k=3, seed=0, beta=(1.0, -0.8), shape=30.0, nt=1):
    rng = np.random.default_rng(seed)
    d = np.datetime64("2018-01-01") + np.arange(n)
    X = rng.normal(size=(n, k))
    lnf0 = -9.0 + 0.3 * np.sin(np.arange(n) / 50.0)
    gt = X[:, : len(beta)] @ np.asarray(beta, float) if beta else np.zeros(n)
    y = np.exp(lnf0 + gt) * rng.gamma(shape, 1.0 / shape, n)
    return PR.Panel(X, lnf0, y, d, d + 1), d[700::50]


def _g(pn, refit, cfg=None):
    return PR.walk(pn, refit, cfg or PR.Cfg())[0]


def _changed(pn, refit, i=4):
    """g на строках до E_i с испорченными y пар t⁺ > D_i и X строк d ≥ E_i; honest — совпадает побитно."""
    D, E = refit[i], refit[i + 1]
    y, X = pn.y.copy(), pn.X.copy()
    y[pn.tp > D] *= 5.0
    X[pn.d >= E] *= -7.0
    bad = PR.Panel(X, pn.lnf0, y, pn.d, pn.tp)
    a, b = _g(pn, refit[: i + 2]), _g(bad, refit[: i + 2])
    k = pn.d < E
    return not np.array_equal(a[k], b[k])


def test_pit_corrupt_future_does_not_change_forecast():
    pn, refit = make()
    assert not _changed(pn, refit)
    g = _g(pn, refit)
    assert (g[pn.d >= refit[0]] != 0).any()                          # проверка не пустая: поправка активна


def test_mutant_closed_plus_one_caught(monkeypatch):
    pn, refit = make()
    orig = PR.closed_pool
    monkeypatch.setattr(PR, "closed_pool", lambda tp, D: orig(tp, np.datetime64(D, "ns") + np.timedelta64(1, "D")))
    assert _changed(pn, refit)


def test_mutant_standardization_whole_sample_caught(monkeypatch):
    pn, refit = make()
    orig = PR.make_std
    monkeypatch.setattr(PR, "make_std", lambda X, T, tk, mode: orig(X, np.arange(len(X)), tk, mode))
    assert _changed(pn, refit)


def test_mutant_clip_stats_whole_sample_caught(monkeypatch):
    pn, refit = make()
    orig = PR.stats_of
    monkeypatch.setattr(PR, "stats_of", lambda x0, T, mode: orig(x0, np.arange(len(x0)), mode))
    assert _changed(pn, refit)


def _spy(monkeypatch):
    calls, orig = [], PR.fit
    monkeypatch.setattr(PR, "fit", lambda X, lnf0, y, lam, c, m, mode="R", pen=None, **k: (calls.append((len(X), c, m, lam)), orig(X, lnf0, y, lam, c, m, mode, pen, **k))[1])
    return calls


def _check_calls(pn, calls, P):
    """Сверка независимым счётом: T_b = пары раньше блока валидации, c, m — только по T_b."""
    assert len(calls) == 10
    for b in range(3):
        T = P[: len(P) - 126 * (3 - b)]
        c, m = np.quantile(pn.x0[T], 0.99), np.minimum(pn.x0[T], np.quantile(pn.x0[T], 0.99)).mean()
        for j in range(3):
            n, cc, mm, _ = calls[3 * b + j]
            assert n == len(T) and cc == pytest.approx(c, rel=1e-12) and mm == pytest.approx(m, rel=1e-12)
    assert calls[9][0] == len(P)


def test_training_blocks_exclude_validation_and_clip_by_training_pool(monkeypatch):
    pn, refit = make()
    calls = _spy(monkeypatch)
    P = PR.closed_pool(pn.tp, refit[3])
    PR.fit_month(pn, P, np.flatnonzero(pn.d >= refit[3])[:5], PR.Cfg())
    _check_calls(pn, calls, P)


def test_mutant_validation_in_training_caught(monkeypatch):
    pn, refit = make()
    orig = PR.blocks
    monkeypatch.setattr(PR, "blocks", lambda tp, P, nb=3, val=126: [(P[: len(P) - val * (nb - b - 1)], v) for b, (_, v) in enumerate(orig(tp, P, nb, val))])
    calls = _spy(monkeypatch)
    P = PR.closed_pool(pn.tp, refit[3])
    with pytest.raises(AssertionError):
        PR.fit_month(pn, P, np.flatnonzero(pn.d >= refit[3])[:5], PR.Cfg())
        _check_calls(pn, calls, P)


def test_mutant_clip_quantile_not_training_pool_caught(monkeypatch):
    pn, refit = make()
    orig = PR.stats_of
    monkeypatch.setattr(PR, "stats_of", lambda x0, T, mode: (lambda c, m: (c * 0.9, m))(*orig(x0, T, mode)))
    calls = _spy(monkeypatch)
    P = PR.closed_pool(pn.tp, refit[3])
    with pytest.raises(AssertionError):
        PR.fit_month(pn, P, np.flatnonzero(pn.d >= refit[3])[:5], PR.Cfg())
        _check_calls(pn, calls, P)


def test_mutant_theta_zero_dropped_from_grid_caught(monkeypatch):
    pn, refit = make(k=8, beta=(), seed=3)

    def no_zero(G, rule, min_w=2, lams=PR.GRID):
        w = {lam: sum(g < 0 for g in G[lam]) for lam in lams}
        return max(lams, key=lambda lam: (w[lam], lam)), w
    monkeypatch.setattr(PR, "decide", no_zero)
    _, months = PR.walk(pn, refit, PR.Cfg())
    assert np.mean([mm["lam"] == 0.0 for mm in months]) < 0.7        # честная доля ≥ 0,7 — test_gl3v_proc_r_known


def _scripted(monkeypatch, improving):
    """fit подменён: θ = 0,5 (даёт точный прогноз y = 1) на вызовах блоков из improving, иначе 0 (G = 0, не лучше)."""
    n, cnt = 1000, [0]
    d = np.datetime64("2018-01-01") + np.arange(n)
    pn = PR.Panel(np.ones((n, 1)), np.full(n, -0.5), np.ones(n), d, d + 1)

    def fake(X, lnf0, y, lam, c, m, mode="R", pen=None, **k):
        i, cnt[0] = cnt[0], cnt[0] + 1
        return np.array([0.5 if (i // 3) in improving or i == 9 else 0.0])
    monkeypatch.setattr(PR, "fit", fake)
    return PR.fit_month(pn, PR.closed_pool(pn.tp, d[900]), np.arange(900, 905), PR.Cfg(min_pool=500))


def test_two_of_three_rule_known_answer(monkeypatch):
    assert _scripted(monkeypatch, {2})["lam"] == 0.0                 # 1 из 3 — отказ
    assert _scripted(monkeypatch, {1, 2})["lam"] == 0.1              # 2 из 3, ничья по λ — больший


def test_mutant_one_of_three_caught(monkeypatch):
    orig = PR.decide
    monkeypatch.setattr(PR, "decide", lambda G, rule, min_w=2, lams=PR.GRID: orig(G, rule, 1, lams))
    with pytest.raises(AssertionError):
        test_two_of_three_rule_known_answer(monkeypatch)


def _s_case():
    pn, refit = make(seed=4)
    X = pn.X.copy()
    ext = np.arange(1500, 1510)
    X[ext] = np.where(np.arange(10)[:, None] % 2 == 0, 1.0, -1.0) * np.array([10.0, -10.0, 0.0])   # вдоль истинной поправки: обе границы достигаются
    pn = PR.Panel(X, pn.lnf0, pn.y, pn.d, pn.tp)
    P = PR.closed_pool(pn.tp, pn.d[1400])
    return PR.fit_month(pn, P, ext, PR.Cfg(s_op=True)), ext


def test_operator_s_pool_mean_one_and_bounds_by_training_pool():
    r, _ = _s_case()
    assert r["lam"] > 0 and np.mean(np.exp(r["g_pool"])) == pytest.approx(1.0, abs=1e-12)
    assert r["g"].max() == pytest.approx(r["g_pool"].max(), abs=1e-12) and r["g"].min() == pytest.approx(r["g_pool"].min(), abs=1e-12)


def test_mutant_operator_s_over_pool_and_forecast_rows_caught(monkeypatch):
    orig = PR.s_final
    monkeypatch.setattr(PR, "s_final", lambda hT, hR: orig(np.concatenate([hT, hR]), hR))
    with pytest.raises(AssertionError):
        test_operator_s_pool_mean_one_and_bounds_by_training_pool()


def test_own_theta_per_ticker_recovers_opposite_signs_and_shared_does_not():
    p1, refit = make(seed=6, beta=(1.0,))
    p2, _ = make(seed=7, beta=(-1.0,))
    pn = PR.Panel(np.vstack([p1.X, p2.X]), np.r_[p1.lnf0, p2.lnf0], np.r_[p1.y, p2.y], np.r_[p1.d, p2.d], np.r_[p1.tp, p2.tp], np.r_[np.zeros(1800, int), np.ones(1800, int)])
    gt = np.r_[p1.X[:, 0], -p2.X[:, 0]]
    ok = pn.d >= refit[0]
    g_own, _ = PR.walk(pn, refit, PR.Cfg(own=True))
    g_sh, _ = PR.walk(pn, refit, PR.Cfg(own=False, std="ticker"))
    assert np.corrcoef(g_own[ok], gt[ok])[0, 1] > 0.9
    assert abs(np.corrcoef(g_sh[ok], gt[ok])[0, 1]) < 0.3
