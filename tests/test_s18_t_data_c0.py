"""S-T-DATA, признаки разд. 3 и условие C0 разд. 6 на синтетике (мутации T-M9, T-M14)."""
import numpy as np
import pandas as pd
import pytest

import test_s18_t_data_h as H
from models_v2.s18 import a_eval_stat as AS
from models_v2.s9 import hv2_dec as DC

T = H.T
N = 1000


def frames(seed=0):
    """lab, cm на bdays 2014-06-02…; ell = доля·p (ℓ ≤ p); два сегмента (разрыв на 500-й строке)."""
    g = np.random.default_rng(seed)
    idx = pd.bdate_range("2014-06-02", periods=N)
    p = g.uniform(5, 50, N)
    c = g.uniform(20, 80, N)
    u = g.uniform(0, 5, N)
    ell = p * g.uniform(0.0, 0.5, N)
    ell[[100, 101, 300]] = 0.0
    rv = c + p + u
    ncov = np.where(g.random(N) < 0.05, 5, 53)
    ncov[:30] = 0
    lab = pd.DataFrame(dict(n_cov=ncov, rv=rv, c=c, p=p, u=u, ell=ell, pprime=p - ell, ell_p=p * g.uniform(0, 0.4, N),
                            ell_s=p * g.uniform(0, 0.4, N), ell_rev=g.uniform(0, 1, N), f2=g.uniform(40, 60, N), n_lag0=3), index=idx)
    seg = np.where(np.arange(N) < 500, 0, 1)
    cm = pd.DataFrame(dict(seg=seg, j=np.arange(N, dtype=float)), index=idx)
    return lab, cm


def feat_of(lab, cm):
    return T.build_feat(lab, cm)


def test_feat_equals_oracle_denominator_floor_zero_and_bound_by_sp():
    lab, cm = frames()
    f, seg = feat_of(lab, cm), cm["seg"].to_numpy()
    first = int(np.argmax(lab["n_cov"].to_numpy() > 0))
    pre = np.arange(N) < first
    w = lambda k: DC.wmean(np.where(pre, np.nan, lab[k].to_numpy(float)), seg, 22)  # noqa: E731
    Lm, tot = w("ell"), w("c") + w("p") + w("u")
    assert np.allclose(f["L_m"], Lm, rtol=1e-12, equal_nan=True)
    assert np.allclose(f["sL"], Lm / tot, rtol=1e-12, equal_nan=True)                  # знаменатель c_m + p_m + u_m
    sp = w("p") / tot
    assert (f["sL"].dropna() <= sp[f["sL"].notna()] + 1e-12).all()                      # ŝ_L ≤ ŝ_p
    x = np.where(pre, np.nan, lab["ell"].to_numpy())
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.log(x / Lm)
    z = np.where((x == 0) & (Lm > 0), np.log(1e-6), z)                                   # нижняя граница при ℓ = 0
    assert np.allclose(f["zL"], z, rtol=1e-12, equal_nan=True)
    assert f["n_floor"].sum() >= 3 and f["zL"].iloc[[100, 101]].eq(np.log(1e-6)).all() and f["zL"].iloc[300] == np.log(1e-6)
    cnt = np.cumsum(np.isfinite(f["sL"].to_numpy()))
    bar = np.cumsum(np.nan_to_num(f["sL"].to_numpy())) / np.maximum(cnt, 1)
    assert np.allclose(f["sL_bar"], np.where(cnt > 0, bar, np.nan), rtol=1e-12, equal_nan=True)   # расширяющееся среднее прошлого


def test_feat_window_does_not_cross_segment_gap_and_is_pit_prefix_stable():
    lab, cm = frames()
    f = feat_of(lab, cm)
    assert f["L_m"].iloc[500:521].isna().all() and f["L_m"].iloc[521:].notna().all()    # окно 22 через разрыв не склеивается
    lab2 = lab.copy()
    lab2.iloc[700:, lab2.columns.get_indexer(["ell", "ell_p", "ell_s", "c", "p", "u", "rv"])] = 7.0
    f2 = feat_of(lab2, cm)
    assert np.array_equal(f.iloc[:700].to_numpy(float), f2.iloc[:700].to_numpy(float), equal_nan=True)   # строка d не видит d' > d


def test_feat_lm_zero_switches_component_off():
    lab, cm = frames()
    lab["ell"] = 0.0
    f = feat_of(lab, cm)
    ok = f["L_m"].notna()
    assert (f.loc[ok, "sL"] == 0).all() and (f.loc[ok, "zL"] == 0).all()


def _c0_frames():
    lab, cm = frames(1)
    f = feat_of(lab, cm)
    cm = cm.assign(p_m=DC.wmean(lab["p"].to_numpy(), cm["seg"].to_numpy(), 22), c_m=DC.wmean(lab["c"].to_numpy(), cm["seg"].to_numpy(), 22))
    return lab, f, cm


def test_c0_rows_known_answer_s0_window_and_constants():
    lab, f, cm = _c0_frames()
    t = T.c0_rows(lab, f, cm)
    v = dict(zip(t["item"], t["value"]))
    s0 = (lab.index >= "2015-01-05") & (lab.index <= "2017-12-29") & (lab["n_cov"].to_numpy() >= 10)
    assert v["n_S0"] == s0.sum() and 0 < s0.sum() < ((lab.index >= "2015-01-05") & (lab.index <= "2017-12-29")).sum()
    a = ((lab["ell"] - lab["ell_p"]) / lab["rv"]).to_numpy()[s0]
    assert v["a_bar"] == pytest.approx(a.mean(), rel=1e-12)
    bm = a[AS.stat_idx(len(a), 10000, 20, 0)].mean(axis=1)                              # блок 20, B 10 000, seed 0
    assert v["a_lo90"] == pytest.approx(np.percentile(bm, 5), rel=1e-12) and v["a_hi90"] == pytest.approx(np.percentile(bm, 95), rel=1e-12)
    rvm = DC.wmean(lab["rv"].to_numpy(), cm["seg"].to_numpy(), 22)
    q, qp = f["L_m"].to_numpy()[s0] / cm["p_m"].to_numpy()[s0], f["L_m_p"].to_numpy()[s0] / cm["p_m"].to_numpy()[s0]
    cs = (cm["c_m"].to_numpy() / rvm)[s0]
    m = np.isfinite(q) & np.isfinite(qp) & (q > 0) & (qp > 0)
    assert v["corr_q_qp"] == pytest.approx(np.corrcoef(np.log(q[m]), np.log(qp[m]))[0, 1], rel=1e-10)
    m = np.isfinite(q) & np.isfinite(cs) & (q > 0) & (cs > 0)
    assert v["corr_q_cshare"] == pytest.approx(np.corrcoef(np.log(q[m]), np.log(cs[m]))[0, 1], rel=1e-10)
    assert (v["const_zero"], v["const_corr"], v["const_block"], v["const_B"], v["const_seed"]) == (0, 0.8, 20, 10000, 0)
    assert {"C0a", "C0b", "C0"} <= set(t["item"])


def test_c0_rows_never_read_dates_from_2018_mutation_t_m9():
    lab, f, cm = _c0_frames()
    base = T.c0_rows(lab, f, cm)
    late = lambda d: d.index >= "2018-01-01"  # noqa: E731
    l2, f2, c2 = lab.copy(), f.copy(), cm.copy()
    l2.loc[late(l2), ["ell", "ell_p", "ell_s", "rv", "c", "p", "f2", "ell_rev"]] = 7.0
    f2.loc[late(f2)] = 7.0
    c2.loc[late(c2), ["p_m", "c_m"]] = 7.0
    assert base.equals(T.c0_rows(l2, f2, c2))
    n_before = ((lab.index < "2015-01-05") & (lab["n_cov"].to_numpy() >= 10)).sum()
    assert n_before > 0 and dict(zip(base["item"], base["value"]))["n_S0"] < ((lab.index <= "2017-12-29") & (lab["n_cov"].to_numpy() >= 10)).sum()


def _table(a_bar, lo, c1, c2):
    return pd.DataFrame([("a_bar", a_bar), ("a_lo90", lo), ("corr_q_qp", c1), ("corr_q_cshare", c2), ("const_zero", 0.0), ("const_corr", 0.8)],
                        columns=["item", "value"])


@pytest.mark.parametrize("args,want", [((0.01, 0.002, 0.5, -0.5), (True, True, True)), ((0.01, -0.001, 0.5, 0.5), (False, True, False)),
                                       ((-0.01, -0.02, 0.5, 0.5), (False, True, False)), ((0.01, 0.002, 0.8, 0.5), (True, False, False)),
                                       ((0.01, 0.002, 0.5, -0.9), (True, False, False)), ((0.01, 0.0, 0.5, 0.5), (False, True, False))])
def test_verdict_known_answers_strict_inequalities(args, want):
    assert T.verdict(_table(*args)) == want
