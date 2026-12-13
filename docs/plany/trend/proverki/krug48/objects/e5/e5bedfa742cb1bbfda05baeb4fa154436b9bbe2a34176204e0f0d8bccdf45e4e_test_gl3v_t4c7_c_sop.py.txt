"""Р5-C7C: оператор S по бумаге (t4c7/s_op.py) — П3 на применённом множителе, совпадение с proc_r для одной бумаги, мутанты уровня."""
from __future__ import annotations

import numpy as np
import pytest

from models_v2.gl3v.common import proc_r_loss as PL
from models_v2.gl3v.t4c7 import s_op as SO


def data(seed=0):
    rng = np.random.default_rng(seed)
    tk = np.repeat([0, 1, 2], [400, 300, 500])
    h = rng.normal(size=len(tk)) * np.array([0.1, 0.5, 1.5])[tk] + np.array([0.0, 2.0, -3.0])[tk]
    return h, tk


def test_mean_applied_multiplier_is_one_for_each_ticker_p3():
    h, tk = data()
    sb = SO.fit_s(h, tk)
    assert SO.level_dev(sb, h, tk) <= 1e-12
    a = np.exp(SO.apply_s(sb, h, tk))
    assert all(abs(a[tk == u].mean() - 1) <= 1e-12 for u in (0, 1, 2))


def test_single_ticker_equals_proc_r_s_final_bitwise():
    h, _ = data()
    h = h[:400]
    out = SO.ln_a(h, np.zeros(400, int), h[:50] * 3, np.zeros(50, int))
    assert out.tobytes() == PL.s_final(h, h[:50] * 3).tobytes()


def test_clip_uses_own_ticker_bounds_not_pool():
    h, tk = data(1)
    sb = SO.fit_s(h, tk)
    out = SO.apply_s(sb, np.array([99.0, -99.0, 99.0]), np.array([0, 1, 2]))
    assert np.allclose(out, [h[tk == 0].max() - sb.lme[0], h[tk == 1].min() - sb.lme[1], h[tk == 2].max() - sb.lme[2]])


def test_pooled_s_would_break_per_ticker_level():
    h, tk = data(2)
    pooled = PL.s_final(h, h)
    a = np.exp(pooled)
    assert max(abs(a[tk == u].mean() - 1) for u in (0, 1, 2)) > 0.1       # общий S не даёт уровень 1 по бумаге
    assert SO.level_dev(SO.fit_s(h, tk), h, tk) <= 1e-12


def test_zero_h_gives_exact_zero():
    z, tk = np.zeros(30), np.repeat([0, 1], 15)
    assert SO.ln_a(z, tk, z, tk).tobytes() == z.tobytes()


def test_ticker_without_training_rows_raises():
    h, tk = data()
    with pytest.raises(ValueError):
        SO.apply_s(SO.fit_s(h, tk), np.zeros(2), np.array([0, 7]))


def test_gate_sees_a_broken_application_line_class_205(monkeypatch):
    """Мутант строки применения (нормировка снята) обязан быть виден воротам уровня: они считаются по `apply_s`, а не отдельным вызовом."""
    h, tk = data(3)
    sb = SO.fit_s(h, tk)
    real = SO.apply_s

    def broken(sb_, hh, tt):
        return real(sb_, hh, tt) + np.array([sb_.lme[u] for u in tt])        # нормировка не вычтена
    monkeypatch.setattr(SO, "apply_s", broken)
    assert SO.level_dev(sb, h, tk) > 1e-3
    monkeypatch.setattr(SO, "apply_s", lambda s, hh, tt: np.clip(hh, -0.01, 0.01))     # k_T-подобная подмена: уровень уходит
    assert SO.level_dev(sb, h, tk) > 1e-3
