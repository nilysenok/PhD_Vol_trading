"""Р6-K8A, K8-1: якорь между рядами — известный ответ на синтетике, F = core при w = 0 / θ = 0, пулы без параметров, плацебо-сдвиг на 252 сессии, PIT, S на применённом множителе."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import proc_r as PR
from models_v2.gl3v.t4c7 import feat_h1 as FE, s_op as S, walk as W
from models_v2.gl3v.t4c7.lin import LinDesign, Rows
from models_v2.gl3v.t4c8 import anc2 as A


def synth(n=620, nt=3, seed=0, w_true=0.6, noise=0.05, signal=True):
    """core, ℓ — случайные; ln y = core + w·ℓ + шум. Порядок строк — (date, ticker), как кадр."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2017-01-02", periods=n + 1)
    fr = []
    for k in range(nt):
        core, ell = -8 + rng.normal(0, 0.3, n), rng.normal(0, 0.4, n)
        lny = core + (w_true if signal else 0.0) * ell + noise * rng.normal(size=n)
        fr.append(pd.DataFrame(dict(date=days[:n], tp=days[1:], tk=k, core=core, ell=ell, y=np.exp(lny))))
    d = pd.concat(fr).sort_values(["date", "tk"]).reset_index(drop=True)
    return d, A.anchor_rows(d["tk"], d["date"], d["tp"], d["y"], d["core"], d["ell"])


def q(rows, lnf):
    return W.m17(rows.y, lnf, rows.tk)


def test_pool_is_geometric_mean_known_answer():
    a, b = np.log([4.0, 9.0, 1.0]), np.log([1.0, 4.0, 1.0])
    assert np.allclose(np.exp(A.pool(a, b)), [2.0, 6.0, 1.0], rtol=0, atol=1e-14)
    assert np.array_equal(A.pool(a, b), 0.5 * a + 0.5 * b)           # без параметров: ровно ½ и ½
    assert np.array_equal(A.pool(a, a), a)


def test_shifted_is_exactly_252_sessions_without_wrap():
    n = 700
    d = pd.bdate_range("2017-01-02", periods=n).to_numpy()
    x = np.arange(n, dtype=float)
    out = A.shifted(x, np.zeros(n, int), d, fill=-1.0)
    assert (out[:252] == -1.0).all() and np.array_equal(out[252:], x[:-252])
    assert out[252] == 0.0 and out[251] == -1.0                         # не 251
    assert not np.array_equal(out[:252], x[-252:])                      # не np.roll
    assert not np.array_equal(out, np.roll(x, 252)) and not np.array_equal(out[252:], x[1:n - 251])


def test_shifted_is_per_ticker_by_date_order_and_fill_array():
    d, rows = synth(n=300, nt=2)
    x = d["core"].to_numpy()
    sh = A.shifted(x, d["tk"], d["date"], fill=np.full(len(d), 7.0))
    for t in (0, 1):
        i = np.flatnonzero(d["tk"] == t)
        assert (sh[i[:252]] == 7.0).all() and np.array_equal(sh[i[252:]], x[i[:-252]])
    perm = np.random.default_rng(1).permutation(len(d))                 # порядок строк не важен — важна дата
    assert np.array_equal(A.shifted(x[perm], d["tk"].to_numpy()[perm], d["date"].to_numpy()[perm])[np.argsort(perm)], A.shifted(x, d["tk"], d["date"]))
    ref = FE.shift_block(x[:, None], d["tk"].to_numpy())[:, 0]          # образец C7: NaN вместо fill
    mine = A.shifted(x, d["tk"], d["date"], fill=np.nan)
    assert np.array_equal(np.isnan(ref), np.isnan(mine)) and np.allclose(ref[~np.isnan(ref)], mine[~np.isnan(mine)], rtol=0, atol=0)
    with pytest.raises(ValueError):
        A.shifted(np.zeros(3), np.zeros(3, int), np.array(["2020-01-01"] * 3, "datetime64[ns]"))


def test_placebo_of_correction_shifts_only_a_and_first_252_have_a_equal_one():
    d, _ = synth(n=300, nt=2)
    f0, b0 = d["core"].to_numpy(), d["core"].to_numpy() + 0.1
    lin = f0 + 0.2 * d["ell"].to_numpy()
    ell_p = f0 + A.shifted(lin - f0, d["tk"], d["date"]) - b0           # ℓ_HHp: ядро текущее, поправка из прошлого
    i = np.flatnonzero(d["tk"] == 0)
    assert np.allclose(ell_p[i[:252]], f0[i[:252]] - b0[i[:252]], rtol=0, atol=1e-15)   # A = 1
    assert np.allclose(ell_p[i[252]], f0[i[252]] + (lin - f0)[i[0]] - b0[i[252]], rtol=0, atol=1e-15)


def test_w0_gives_core_bitwise_and_zero_design_gives_core():
    d, rows = synth(n=300, nt=2)
    des = A.AnchorDesign(w_fixed=0.0)
    par = des.fit(rows)
    assert par.w == 0.0
    lna = S.apply_s(S.fit_s(des.h(par, rows), rows.tk), des.h(par, rows), rows.tk)
    assert (lna == 0.0).all() and np.array_equal(rows.base_ln + lna, rows.base_ln)   # h постоянна по бумаге ⇒ ln A = 0 побитно
    z = A.AnchorDesign()
    assert (z.h(z.zero(), rows) == 0).all() and (S.apply_s(S.fit_s(np.zeros(len(rows.tk)), rows.tk), z.h(z.zero(), rows), rows.tk) == 0).all()


def test_ell_zero_gives_F_equal_core_bitwise_over_walk():
    d, _ = synth()
    rows = A.anchor_rows(d["tk"], d["date"], d["tp"], d["y"], d["core"], A.ell_of(d["core"], d["core"]))
    lnf, snaps = A.anchor_walk(rows)
    assert np.array_equal(lnf, rows.base_ln) and any(s.active for s in snaps)


def test_theta_zero_and_inactive_months_give_core_bitwise_and_level_property():
    d, rows = synth(w_true=0.0, signal=False, noise=0.3, seed=3)
    lnf, snaps = A.anchor_walk(rows)
    dd = rows.d
    ends = [s.D for s in snaps[1:]] + [dd.max() + np.timedelta64(1, "D")]
    first_active = next(s.D for s in snaps if s.active)
    assert (lnf[dd < first_active] == rows.base_ln[dd < first_active]).all() and not snaps[0].active
    for s, e in zip(snaps, ends):
        m = (dd >= s.D) & (dd < e)
        if s.point is None:                                              # θ = 0 в сетке R: F = core побитно
            assert np.array_equal(lnf[m], rows.base_ln[m])
        else:
            assert s.level_dev <= 1e-12 and 0.0 <= s.params["w"] <= 1.0
    assert any(s.active for s in snaps)


def test_known_answer_noiseless_recovers_w_and_a_free():
    d, rows = synth(n=300, noise=0.0, w_true=0.6)
    des = A.AnchorDesign()
    par = des.fit(rows)
    h = des.h(par, rows)
    resid = h - 0.6 * rows.ell                                           # остаётся свободный член бумаги
    assert par.w == pytest.approx(0.6, abs=1e-4)
    for t in range(3):
        assert np.ptp(resid[rows.tk == t]) < 1e-3


def test_main_form_equals_lin_design_without_x_columns():
    d, rows = synth(n=300)
    mine, ref = A.AnchorDesign().fit(rows), LinDesign(True).fit(rows, 0.0)
    assert mine.w == pytest.approx(ref.w, abs=1e-8) and np.allclose(mine.a, ref.a, atol=1e-7)
    assert 0.0 <= mine.w <= 1.0


def test_walk_with_signal_improves_over_core_and_w_in_unit_interval():
    d, rows = synth(w_true=0.6, noise=0.05)
    lnf, snaps = A.anchor_walk(rows)
    act = [s for s in snaps if s.point is not None]
    assert act and all(0.0 <= s.params["w"] <= 1.0 for s in act) and np.mean([s.params["w"] for s in act[-5:]]) == pytest.approx(0.6, abs=0.1)
    m = rows.d >= act[0].D
    assert q(rows.take(np.flatnonzero(m)), lnf[m]) < q(rows.take(np.flatnonzero(m)), rows.base_ln[m])


def test_pit_future_rows_do_not_change_past_issues():
    d, rows = synth(n=620)
    lnf, _ = A.anchor_walk(rows)
    cut = np.datetime64(pd.Timestamp("2018-12-31"))
    past = rows.d <= cut
    # будущие строки (d > cut) — другие y и ℓ
    fut = ~past
    y2, e2 = rows.y.copy(), rows.ell.copy()
    y2[fut], e2[fut] = y2[fut] * 5.0, -e2[fut]
    lnf2, _ = A.anchor_walk(Rows(rows.tk, e2, rows.X, rows.base_ln, y2, rows.d, rows.tp))
    assert np.array_equal(lnf[past], lnf2[past])
    lnf3, _ = A.anchor_walk(rows.take(np.flatnonzero(past)))             # и вовсе без будущих строк
    assert np.array_equal(lnf[past], lnf3)


def test_S_is_per_ticker_on_applied_multiplier():
    d, rows = synth(n=300)
    des = A.AnchorDesign()
    par = des.fit(rows)
    hT = des.h(par, rows)
    sb = S.fit_s(hT, rows.tk)
    assert S.level_dev(sb, hT, rows.tk) <= 1e-12 and set(sb.lo) == {0, 1, 2}
    pooled = S.fit_s(hT, np.zeros(len(hT), int))
    assert pooled.lme[0] != sb.lme[0] or pooled.lo[0] != sb.lo[0]       # пул 17 бумаг дал бы иные границы


def test_proc_r_compat_panel_and_cfg_run():
    d, rows = synth(n=400)
    pn = A.to_panel(rows)
    nt = 3
    assert pn.X.shape == (len(rows.y), nt + 1) and np.array_equal(pn.X[:, nt], rows.ell) and np.array_equal(pn.lnf0, rows.base_ln)
    c = A.cfg(nt, min_pool=300, val=60)
    assert (c.pen[: nt + 1] == 0).all()
    P = PR.closed_pool(pn.tp, np.datetime64("2018-12-31", "ns"))
    out = PR.fit_month(pn, P, np.flatnonzero(pn.d > np.datetime64("2018-12-31", "ns"))[:10], c)
    assert out["active"] and out["theta"].shape == (nt + 1,)
    assert A.cfg(nt, delta=True).pen.tolist() == [0.0] * (nt + 1) + [1.0] * nt and A.to_panel(rows, delta=True).X.shape[1] == 2 * nt + 1
