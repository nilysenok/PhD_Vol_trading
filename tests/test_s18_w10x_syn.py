"""W10 MT: итоговые таблицы W10 (`w10x*`) на синтетике с известным ответом. Независимые формулы теста (DM по Ньюи–Уэсту, концентрация, пороги) — не вызовы проверяемого кода.
Функции `chk_*` — детекторы: на честном модуле молчат, на мутанте (копия исходника, см. `test_s18_w10x_mut`) поднимают AssertionError или SystemExit."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import a_eval_tab as AT
from models_v2.s18 import w10x as X
from models_v2.s18 import w10x_diag as DG

DAY = pd.Timestamp("2022-02-24")


def own_ql(rv, F):
    r = np.asarray(rv, float) / np.asarray(F, float)
    return r - np.log(r) - 1.0


def own_nw(lb, lh, lag):
    """p DM односторонний «h лучше b»: d = l_b − l_h, Бартлетт; z = mean/√var."""
    d = np.asarray(lb, float) - np.asarray(lh, float)
    n, u = len(d), d - d.mean()
    lrv = float((u * u).sum()) / n + sum(2 * (1 - k / (lag + 1)) * float((u[k:] * u[:-k]).sum()) / n for k in range(1, lag + 1))
    z = float(d.mean()) / math.sqrt(lrv / n)
    return 0.5 * math.erfc(z / math.sqrt(2)), z


def calendar(n=2198):
    tp = pd.bdate_range("2018-01-04", periods=n)
    d = tp.to_series().shift(1)
    d.iloc[0] = tp[0] - pd.offsets.BDay(1)
    return tp, pd.DatetimeIndex(d.to_numpy())


def losses(seed=3, n=2198):
    g = np.random.default_rng(seed)
    lb = 0.2 + 0.05 * g.random(n)
    return lb, lb - 0.004 + 0.02 * (g.random(n) - 0.5)


def test_row_delta_pct_and_dm_direction_known_answer():
    tp, _ = calendar(600)
    lb, lh = losses(n=600)
    ls = {"h": lh, "b": lb}
    r = AT._row("main", "M", "x", "h", "b", ls, tp, np.ones(600, bool))
    rv = AT._row("main", "M", "x", "b", "h", ls, tp, np.ones(600, bool))
    assert r["delta_pct"] == pytest.approx(100 * (lh.mean() - lb.mean()) / lb.mean(), rel=1e-12) and r["delta_pct"] < 0
    p, z = own_nw(lb, lh, S.nw_lag(600))
    assert z > 0 and r["p_dm"] == pytest.approx(p, rel=1e-9) and r["p_dm"] < 0.5, "H1: ряд лучше базы — малое p при Δ < 0"
    assert rv["delta_pct"] > 0 and rv["p_dm"] > 0.5 and rv["p_dm"] == pytest.approx(own_nw(lh, lb, S.nw_lag(600))[0], rel=1e-9)
    assert (1 - rv["p_boot"]) != r["p_boot"], "p бутстрапа не равно 1 − p обратной строки (№ 193)"


def test_holm_min_one_n_p_known_answers_and_n_is_not_row_count():
    for p, want in ((0.00003, 0.03129), (0.0004, 0.4172), (0.01, 1.0), (0.5, 1.0)):
        assert S.holm_n([p], 1043)[0] == pytest.approx(want, abs=1e-12)
    assert S.holm_n([0.001, 0.01, 0.2], 10).tolist() == pytest.approx([0.01, 0.09, 1.0])
    assert S.holm_n([0.0004], 19)[0] != S.holm_n([0.0004], 1043)[0]


def chk_verdict(M):
    cases = ((-1, .01, .01, .01, "подтверждено"), (-1, .01, .05, .01, "номинально"), (-1, .01, .01, .05, "номинально"), (-1, .01, .06, .01, "номинально"),
             (-1, .01, .01, .06, "номинально"), (-1, .06, 1, 1, "численно лучше"), (-1, .05, 1, 1, "численно лучше"), (0, .001, .001, .001, "пользы не показала"),
             (.5, 0., 0., 0., "пользы не показала"))
    for dl, pd_, ph, ps, want in cases:
        got = M.verdict(dl, pd_, ph, ps)
        assert got.startswith(want), (dl, pd_, ph, ps, got)


def test_verdict_confirmed_only_when_delta_negative_holm_and_spa_below_005():
    chk_verdict(X)
    assert X.verdict(-1, .01, .01, .01, "имя").startswith("имя: подтверждено") and "не независимое подтверждение" in X.verdict(-1, .01, .01, .01)


def chk_ident(M):
    r = dict(qlike_h=0.2123456789012, qlike_b=0.2, delta_pct=1.0, lo90=-1.0, hi90=2.0, p_dm=0.123456789012345, p_dm_lag5=0.3, p_boot=0.4, n=2198)
    f = {k: (v if k == "n" else float("%.12g" % v)) for k, v in r.items()}
    assert M.ident(r, f, "w").startswith("=")
    for bad in (dict(r, p_dm=r["p_dm"] + 1e-6), dict(r, n=2197), dict(r, delta_pct=-r["delta_pct"]), dict(r, p_boot=1 - r["p_boot"])):
        try:
            M.ident(bad, f, "w")
        except SystemExit:
            continue
        raise AssertionError("расхождение со строкой оценщика не поймано")


def test_ident_12_digits_pass_and_any_real_difference_refused():
    chk_ident(X)


def chk_day(M):
    tp = pd.bdate_range("2021-06-01", periods=400)
    day = np.asarray(tp == DAY)
    assert day.sum() == 1
    qb = 0.2 + 0.001 * np.arange(400) % 7
    lh = qb + 0.01
    lh[day] = qb[day] - 5.0
    ls = {"h": lh, "b": qb}
    delta = 100 * (lh.mean() - qb.mean()) / qb.mean()
    k = M.day_cols(ls, "h", "b", tp, delta)
    c = 100 * (-5.0) / (400 * qb.mean())
    w = 100 * (lh[~day].mean() - qb[~day].mean()) / qb[~day].mean()
    assert k["c_day_20220224"] == pytest.approx(c, rel=1e-12) and k["delta_wo_day"] == pytest.approx(delta - c, rel=1e-12)
    assert k["delta_2197"] == pytest.approx(w, rel=1e-9) and delta < 0 <= w and k["on_day"] is True
    assert k["p_dm_2197"] == pytest.approx(own_nw(qb[~day], lh[~day], S.nw_lag(399))[0], rel=1e-9)
    try:
        M.day_cols(ls, "h", "b", tp, -delta)
    except SystemExit:
        return
    raise AssertionError("Δ с обратным знаком принята тождеством Δ − c")


def test_day_contribution_known_answer_and_identity_refuses_wrong_sign():
    chk_day(DG)


def chk_years(M, drop=None):
    tp, _ = calendar()
    lb, lh = losses()
    delta = 100 * (lh.mean() - lb.mean()) / lb.mean()
    keep = np.ones(len(tp), bool)
    if drop is not None:
        keep[drop] = False
    rows = pd.DataFrame(M.year_rows(tp[keep], {"h": lh[keep], "b": lb[keep]}, "x", "h", "b"))
    for kind in ("period", "half"):
        assert abs(rows[rows["kind"] == kind]["contrib_pct"].sum() - delta) < 1e-10, "Σ c_p ≠ Δ полной выборки"
    assert rows["sum_gap"].max() <= 1e-10
    r20 = rows[(rows["kind"] == "period") & (rows["period"] == "2020")].iloc[0]
    m20 = np.asarray(tp.year == 2020)
    assert r20["contrib_pct"] == pytest.approx(100 * (lh[m20] - lb[m20]).sum() / (len(tp) * lb.mean()), rel=1e-9)
    assert r20["delta_pct"] == pytest.approx(100 * (lh[m20].mean() / lb[m20].mean() - 1), rel=1e-9)
    return rows


def test_years_contributions_sum_to_delta_and_known_year_and_dropped_date_breaks():
    rows = chk_years(DG)
    assert len(rows) == 12 and set(rows["kind"]) == {"period", "half"}
    with pytest.raises(AssertionError):
        chk_years(DG, drop=1000)


def own_thr(rv, tp, d, i):
    c = [j for j in range(len(rv)) if tp[j] <= d[i]]
    return (np.percentile(rv[c], 90), np.percentile(rv[c], 10)) if len(c) >= 252 else (np.nan, np.nan)


def chk_pit(M):
    tp, d = calendar()
    rv = np.exp(np.random.default_rng(5).normal(size=len(tp)))
    q90, q10 = M.thresholds(rv, tp, d)
    for i in (10, 251, 252, 253, 700, 1500, 2197):
        w = own_thr(rv, tp, d, i)
        assert np.allclose([q90[i], q10[i]], w, equal_nan=True, rtol=0, atol=1e-12), i
    assert np.isnan(q90[:252]).all() and not np.isnan(q90[252:]).any()
    bad = rv.copy()
    bad[1501:] *= 7
    b90, b10 = M.thresholds(bad, tp, d)
    assert np.array_equal(q90[:1501], b90[:1501], equal_nan=True) and np.array_equal(q10[:1501], b10[:1501], equal_nan=True), "порча будущего меняет пороги прошлого"
    return rv, tp, q90, q10


def test_pit_thresholds_known_answer_closed_pairs_only_and_future_corruption_invisible():
    chk_pit(DG)


def chk_price(M):
    rv, tp, q90, q10 = chk_pit(M)
    gr = M.groups(rv, q90, q10)
    exp = np.where(np.isnan(q90), "na", np.where(rv > q90, "hi", np.where(rv < q10, "lo", "mid")))
    assert (gr == exp).all() and {"na", "hi", "lo", "mid"} == set(gr)
    lb, lh = losses(7)
    delta = 100 * (lh.mean() - lb.mean()) / lb.mean()
    rows = pd.DataFrame(M.price_rows(lh, lb, gr, "x", "h", "b", delta)).set_index("period")
    assert abs(rows["contrib_pct"].sum() - delta) < 1e-10 and rows["sum_gap"].max() <= 1e-10, "Σ c_g ≠ Δ"
    for g in ("hi", "lo", "mid", "na"):
        m = gr == g
        assert rows.at[g, "contrib_pct"] == pytest.approx(100 * (lh[m] - lb[m]).sum() / (len(rv) * lb.mean()), rel=1e-9) and rows.at[g, "n"] == m.sum()
        assert rows.at[g, "delta_pct"] == pytest.approx(100 * (lh[m].mean() / lb[m].mean() - 1), rel=1e-9)
    assert rows["share_dates"].sum() == pytest.approx(1.0)
    return gr, lh, lb, delta


def test_price_groups_known_answer_sum_equals_delta_and_dropped_date_breaks():
    gr, lh, lb, delta = chk_price(DG)
    k = np.delete(np.arange(len(lh)), 1000)
    rows = pd.DataFrame(DG.price_rows(lh[k], lb[k], gr[k], "", "", "", delta))
    assert abs(rows["contrib_pct"].sum() - delta) > 1e-6


def chk_conc(M):
    n = 2198
    tp = pd.bdate_range("2018-01-04", periods=n)
    g = np.zeros(n)
    m18 = np.flatnonzero(tp.is_month_start)[1:23]
    g[m18] = 0.03
    j = np.flatnonzero(tp >= "2020-01-01")[:88]
    g[j] = 0.01
    g[np.flatnonzero(tp >= "2023-01-02")[:30]] = -0.02
    lb = np.full(n, 0.2)
    lh = lb - g
    G = 22 * 0.03 + 88 * 0.01 - 30 * 0.02
    mon = {}
    for t, v in zip(tp.strftime("%Y-%m"), g):
        mon[t] = mon.get(t, 0.0) + v
    top3 = sorted(mon, key=lambda k: -mon[k])[:3]
    k = M.conc(lh, lb, tp)
    assert (k["k1"], k["k5"]) == (22, 110) and k["G"] == pytest.approx(G)
    assert k["share_top1"] == pytest.approx(0.66 / G) and k["share_top5"] == pytest.approx(1.54 / G)
    assert k["share_top3m"] == pytest.approx(sum(mon[t] for t in top3) / G) and k["months_top3"] == "|".join(top3)
    for key, kk in (("delta_wo_top1", 22), ("delta_wo_top5", 110)):
        keep = np.ones(n, bool)
        keep[np.argsort(-g, kind="stable")[:kk]] = False
        assert k[key] == pytest.approx(100 * (lh[keep].mean() - lb[keep].mean()) / lb[keep].mean(), rel=1e-9)
    kn = M.conc(lb + 0.01, lb, tp)
    assert all(math.isnan(kn[s]) for s in ("share_top1", "share_top5", "share_top3m")) and "G ≤ 0" in kn["months_top3"]


def test_concentration_known_answer_by_net_gain_G_and_empty_when_G_nonpositive():
    chk_conc(DG)


def test_report_formatting_helpers():
    from models_v2.s18 import w10x_doc as DOC
    assert DOC.pct(-0.594216) == "-0.594 %" and DOC.pct(0.4338) == "+0.434 %" and DOC.f(float("nan")) == "—" and DOC.f(0.0072331, "%.4g") == "0.007233"
