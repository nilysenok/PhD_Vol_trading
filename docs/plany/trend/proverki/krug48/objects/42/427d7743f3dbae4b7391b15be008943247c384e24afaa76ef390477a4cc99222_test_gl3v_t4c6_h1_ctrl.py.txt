"""Р5-C6H1, G6: контроли N1p, G2p (сдвиг на 252 без переноса) и к2 (блоки по 22, seed 1…19) разрушают привязку ко времени и сохраняют значения (класс № 218 е)."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4 import c1_stage as ST
from models_v2.gl3v.t4c6 import h1_walk as W
from models_v2.gl3v.t4c6.h1_syn import make_panel


@pytest.fixture(scope="module")
def panel():
    fr, feat = make_panel(n_days=760, n_tick=6, seed=31, beta=0.35)
    return fr, feat, ST.steps_of(fr)


def check_shift(fn, feat):
    """Свойство сдвига: ровно 252 сессии бумаги, первые 252 — NaN, значения не переносятся с конца."""
    s = fn(feat, "q")
    for _, g in feat.groupby("ticker"):
        v, o = s.loc[g.index].to_numpy(float), g["q"].to_numpy(float)
        assert np.isnan(v[:252]).all()
        assert np.array_equal(v[252:], o[:-252])


def test_shift_known_answer_no_wrap(panel):
    check_shift(W.shifted, panel[1])


def test_perm_keeps_values_per_ticker_and_blocks_and_changes_order(panel):
    _, feat, _ = panel
    s = W.permuted(feat, "q", seed=3)
    for _, g in feat.groupby("ticker"):
        o, v = g["q"].to_numpy(), s.loc[g.index].to_numpy()
        n = len(o) // 22 * 22
        assert np.array_equal(np.sort(v), np.sort(o))
        assert np.array_equal(v[n:], o[n:])  # хвост неполного блока на месте
        assert not np.array_equal(v, o)
        blocks_o = {tuple(b) for b in o[:n].reshape(-1, 22)}
        assert {tuple(b) for b in v[:n].reshape(-1, 22)} == blocks_o  # блоки целиком, внутри блока порядок прежний


def test_perm_depends_on_seed_only_and_needs_seed(panel):
    fr, feat, _ = panel
    a, b, c = (W.permuted(feat, "q", s).to_numpy() for s in (1, 1, 2))
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    with pytest.raises(ValueError):
        W.x_of("N1k", fr, feat)


def test_controls_destroy_time_link_main_keeps_it(panel):
    """Истинная связь: ln y − lf = 0,35·q_d. N1 восстанавливает её, N1p и N1k (19 перестановок) — нет."""
    fr, feat, steps = panel
    lf0 = fr["lf"].to_numpy(float)
    q = W.x_of("N1", fr, feat)

    def link(out, mask):
        return float(np.corrcoef((out - lf0)[mask], q[mask])[0, 1])
    main, log = W.run_step("N1", fr, feat, lf0, steps)
    act = np.isin(np.arange(len(fr)), np.concatenate([s.test for s, m in zip(steps, log) if m["on"]]))
    assert link(main, act) > 0.9
    p, logp = W.run_step("N1p", fr, feat, lf0, steps)
    actp = act & np.isfinite(W.x_of("N1p", fr, feat))
    assert abs(link(p, actp)) < 0.2
    for seed in (1, 7, 19):
        k, _ = W.run_step("N1k", fr, feat, lf0, steps, seed=seed)
        assert abs(link(k, act)) < 0.35  # блок 22 сохраняет автокорреляцию, но не привязку к дате


def test_control_error_not_better_than_main(panel):
    fr, feat, steps = panel
    lf0, y = fr["lf"].to_numpy(float), fr["y"].to_numpy(float)

    def ql(lf, m):
        r = y[m] / np.exp(lf[m])
        return float(np.mean(r - np.log(r) - 1))
    main, log = W.run_step("N1", fr, feat, lf0, steps)
    act = np.isin(np.arange(len(fr)), np.concatenate([s.test for s, m in zip(steps, log) if m["on"]]))
    p, _ = W.run_step("N1p", fr, feat, lf0, steps)
    k, _ = W.run_step("N1k", fr, feat, lf0, steps, seed=5)
    assert ql(main, act) < ql(p, act) - 0.01 and ql(main, act) < ql(k, act) - 0.01


def test_g2_controls_are_defined_on_g2_column_only(panel):
    fr, feat, steps = panel
    assert W.SPEC["G2p"] == ("xG", "shift") and W.SPEC["G2k"] == ("xG", "perm")
    a = W.x_of("G2p", fr, feat)
    assert np.isnan(a[fr["date"].to_numpy() < np.sort(fr["date"].unique())[252]]).all()


def test_to_the_same_rows_controls_have_same_coverage_rule(panel):
    """Контроль на строках без значения — база (как у основной ступени), не нули и не перенос."""
    fr, feat, steps = panel
    lf0 = fr["lf"].to_numpy(float)
    p, _ = W.run_step("N1p", fr, feat, lf0, steps)
    x = W.x_of("N1p", fr, feat)
    assert (p[~np.isfinite(x)] == lf0[~np.isfinite(x)]).all()
