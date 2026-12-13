"""Р7-K11A, K11A-1: оператор нормировки S (`snorm11a`) — известный ответ, S(0) ≡ 0 побитно, уровень на применённом ряду, только пул T; мутанты A-M1…A-M4 (исходный текст в памяти, без записи)."""
from __future__ import annotations

import numpy as np
import pytest

from models_v2.gl3v.t4c11a import snorm11a as SN
from tests.test_gl3v_t4c11a_helpers import mutant

MOD = "models_v2.gl3v.t4c11a.snorm11a"


def data(seed=1, n=400):
    rng = np.random.default_rng(seed)
    tk = np.repeat([0, 1, 2], n)
    g = np.concatenate([rng.normal(m, s, n) for m, s in ((0.1, 0.3), (-0.2, 0.5), (0.0, 0.1))])
    T = np.zeros(len(g), bool)
    T[np.concatenate([np.arange(0, 250), n + np.arange(0, 250), 2 * n + np.arange(0, 250)])] = True    # пул — первые 250 строк бумаги, остальное — прогноз
    return g, tk, T


def test_known_answer_per_ticker_on_pool_only():
    g, tk, T = data()
    sb = SN.fit_s(g, tk, T)
    for t in (0, 1, 2):
        r = (tk == t) & T
        assert sb[t] == (g[r].min(), g[r].max(), pytest.approx(np.log(np.exp(g[r]).mean()), abs=1e-15))
    out = SN.s_op(g, tk, T)
    assert SN.level_dev(out, tk, T) <= 1e-12
    for t in (0, 1, 2):                                                          # вне пула — значение зажато границами пула и сдвинуто
        r = tk == t
        assert out[r].max() <= sb[t][1] - sb[t][2] + 1e-15 and out[r].min() >= sb[t][0] - sb[t][2] - 1e-15


def test_zero_gives_zero_bitwise():
    g, tk, T = data()
    out = SN.s_op(np.zeros_like(g), tk, T)
    assert np.array_equal(out.view(np.int64), np.zeros_like(g).view(np.int64))


def test_fit_uses_only_pool_rows():
    g, tk, T = data()
    g2 = g.copy()
    g2[~T] = g2[~T] * 5 + 3                                                      # меняем только строки прогноза
    assert SN.fit_s(g, tk, T) == SN.fit_s(g2, tk, T)


def test_refuses_ticker_with_less_than_two_rows_in_pool():
    g, tk, T = data()
    T = T.copy()
    T[(tk == 1)] = False
    T[np.flatnonzero(tk == 1)[0]] = True
    with pytest.raises(SystemExit):
        SN.fit_s(g, tk, T)


def test_apply_refuses_unknown_ticker():
    g, tk, T = data()
    sb = SN.fit_s(g, tk, T)
    sb.pop(2)
    with pytest.raises(SystemExit):
        SN.apply_s(sb, g, tk)


def test_mutation_am1_s_by_all_rows_caught():                                    # A-M1: границы и нормировка по всем строкам, а не по пулу
    m = mutant(MOD, "r = (tk == t) & m\n", "r = (tk == t)\n")
    g, tk, T = data()
    g2 = g.copy()
    g2[~T] = g2[~T] * 5 + 3
    assert m.fit_s(g, tk, T) != m.fit_s(g2, tk, T)                              # мутант видит строки прогноза: свойство «только пул» его ловит


def test_mutation_am2_common_over_tickers_caught():                              # A-M2: одна нормировка на все бумаги
    m = mutant(MOD, "        r = (tk == t) & m\n", "        r = m\n")
    g, tk, T = data()
    out = m.apply_s(m.fit_s(g, tk, T), g, tk)
    assert m.level_dev(out, tk, T) > 1e-6                                        # у мутанта уровень по бумаге не равен 1; боевой путь проходит
    assert SN.level_dev(SN.s_op(g, tk, T), tk, T) <= 1e-12


def test_mutation_am3_no_clip_caught():                                          # A-M3: без зажима границами пула
    m = mutant(MOD, "np.clip(g[r], lo, hi) - c", "g[r] - c")
    g, tk, T = data()
    sb = SN.fit_s(g, tk, T)
    ok, bad = SN.apply_s(sb, g, tk), m.apply_s(sb, g, tk)
    assert not np.array_equal(ok, bad)                                           # мутант выходит за границы пула, боевой путь — нет
    assert all(ok[tk == t].max() <= v[1] - v[2] + 1e-15 and ok[tk == t].min() >= v[0] - v[2] - 1e-15 for t, v in sb.items())
    assert any(bad[tk == t].max() > v[1] - v[2] + 1e-9 for t, v in sb.items())


def test_mutation_am4_no_level_subtraction_caught():                             # A-M4: без вычитания ln mean e^g — уровень ≠ 1, проверка по применённому ряду падает
    m = mutant(MOD, "np.clip(g[r], lo, hi) - c", "np.clip(g[r], lo, hi)")
    g, tk, T = data()
    with pytest.raises(RuntimeError):
        m.s_op(g, tk, T)


def test_level_checked_on_applied_series_not_separate_call(monkeypatch):         # № 205: подмена строки применения не оставляет ворота пустыми
    g, tk, T = data()
    monkeypatch.setattr(SN, "apply_s", lambda sb, g_, tk_: np.clip(g_, -1, 1))
    with pytest.raises(RuntimeError):
        SN.s_op(g, tk, T)
