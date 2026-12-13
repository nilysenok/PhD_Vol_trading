"""AM-SYN, тестировщик (Y.G1): проход четырёх рядов = протокол R (S_AM_SPEC разд. 2, 4).
Известный ответ — независимый пересчёт месяца кодом теста (свои блоки, свой `decide`, `RL.fit_r` / `am_model.fit_q`); вложения; одинаковое включение (AM-M16)."""
import numpy as np
import pandas as pd
import pytest
import torch

import test_s18_am_walk_h as H
from models_v2.s18 import am_model as AMo
from models_v2.s18 import am_walk as AW
from models_v2.s18 import cm_layers as CL
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW

Y = H.y_null(0)
ACT = H.active_months()
PICK = [ACT[0][0], ACT[len(ACT) // 2][0], ACT[-1][0]]
LAMS = (1e-1, 1e-2, 1e-3)
_runs: dict = {}


def run(kind, positions):
    key = (kind, tuple(positions))
    if key not in _runs:
        _runs[key] = H.run(kind, Y, list(positions))
    return _runs[key]


def own_blocks(P, nb=3, val=126):
    return [(P[: len(P) - val * (nb - b)], P[len(P) - val * (nb - b): len(P) - val * (nb - b - 1)]) for b in range(nb)]


def own_decide(G):
    w = {lam: int(sum(g < 0 for g in G[lam])) for lam in LAMS}
    ok = [lam for lam in LAMS if w[lam] >= 2]
    if not ok:
        return 0.0, w
    top = max(w[lam] for lam in ok)
    return max(lam for lam in ok if w[lam] == top), w


def derive(kind, a):
    """Месяц a независимо: пул = пары t⁺ ≤ D, блоки 3 × 126, c, m по T_b, G по обычной QLIKE уровня F, правило «≥ 2 из 3», финал на P."""
    c = AW.ctx(kind, Y)
    D = c.x["d"].iloc[a]
    tp = np.asarray(c.x["t_plus"], "datetime64[ns]")
    P = np.flatnonzero(tp <= np.datetime64(D))
    P = P[np.argsort(tp[P], kind="stable")]
    q = getattr(c, "q", None)

    def fit(T, lam, cc, mm):
        if kind == "AMX":
            return AMo.fit_q(c.view_train(T), q[T], lam, cc, mm)
        return RL.fit_r(c.view_train(T), "CK", lam, cc, mm, "R", corr=True)

    def lnf(th, V):
        if kind == "AMX":
            return RL.ln_f(AMo.lnc_q(torch.as_tensor(th), c.view(V), q[V]), c.view(V)).numpy()
        return RL.ln_f(torch.as_tensor(RL.predict_lnc(th, c.view(V), "CK")), c.view(V)).numpy()

    G = {lam: [] for lam in LAMS}
    for T, V in own_blocks(P):
        cc, mm = RL.clip_stats(c.x0_train, T)
        base = float(RL.ell(c.rv[V], c.lnf0[V]).mean())
        for lam in LAMS:
            G[lam].append(float(RL.ell(c.rv[V], lnf(fit(T, lam, cc, mm), V)).mean()) - base)
    lam, w = own_decide(G)
    cc, mm = RL.clip_stats(c.x0_train, P)
    th = np.zeros(7 if kind == "AMX" else 6)
    if lam > 0:
        r = fit(P, lam, cc, mm)
        th = np.asarray(r if kind == "AMX" else np.mean(r, axis=0), float)
    return dict(P=P, lam=lam, w=w, G=G, c=cc, m=mm, theta=th)


def test_decide_and_blocks_are_objects_of_r_walk():
    assert AW.decide is RW.decide and AW.blocks is RW.blocks
    P = np.arange(700)
    for (T, V), (T2, V2) in zip(AW.blocks(P), own_blocks(P)):
        assert np.array_equal(T, T2) and np.array_equal(V, V2) and len(V) == 126
    assert AW.KINDS == H.KINDS


def test_106_months_75_active_from_2020_08_03_pool_ge_630():
    c = H.stub()
    assert len(H.months()) == 106 and len(ACT) == 75
    assert H.dates()[ACT[0][0]] == pd.Timestamp("2020-08-03")
    pools = [len(RL.pool_of("CK", c.D, c.x, a)) for a, _ in H.months()]
    act = [d >= pd.Timestamp("2020-08-03") for d in H.dates()[[a for a, _ in H.months()]]]
    assert [p >= RW.MIN_POOL for p in pools] == act and RW.MIN_POOL == 630


@pytest.mark.parametrize("kind", H.KINDS)
def test_month_matches_independent_derivation(kind):
    for a in (PICK[0], PICK[1]):
        df, ex = run(kind, [a]), derive(kind, a)
        row = df.iloc[a]
        assert bool(row["active"]) and int(row["n_train"]) == len(ex["P"]) and row["lam"] == ex["lam"]
        assert [row["w_" + k] for k in ("1e-1", "1e-2", "1e-3")] == [ex["w"][lam] for lam in LAMS]
        got = np.array([[row["G_%s_b%d" % (k, b + 1)] for b in range(3)] for k in ("1e-1", "1e-2", "1e-3")])
        np.testing.assert_allclose(got, np.array([ex["G"][lam] for lam in LAMS]), rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose([row["c"], row["m"]], [ex["c"], ex["m"]], rtol=1e-12)
        cols = ["gam_c", "gam_p", "th_c0", "th_p0", "th_c1", "th_p1"] + (["theta_q"] if kind == "AMX" else [])
        np.testing.assert_allclose(row[cols].to_numpy(float), ex["theta"], rtol=1e-6, atol=1e-8)


def test_inactive_month_is_cfg8_and_pool_below_630():
    a_last_inactive = max(a for a, _ in H.months() if a < ACT[0][0])
    b = dict(H.months())[a_last_inactive]
    for kind in H.KINDS:
        df = H.run(kind, Y, [a_last_inactive])
        s = slice(a_last_inactive, b)
        assert not df["active"].iloc[s].any() and (df["n_train"].iloc[s] < 630).all()
        assert np.array_equal(df["C"].to_numpy()[s], df["cfg8"].to_numpy()[s]) and df["lam"].iloc[s].isna().all()
        if kind == "AMX":
            assert (df["theta_q"].iloc[s] == 0.0).all()


def test_same_inclusion_n_train_and_active_equal_across_four_kinds():
    """AM-M16: до r₀ часы календарные во всех рядах; пул и включение одни и те же (класс № 174)."""
    dfs = {k: run(k, PICK) for k in H.KINDS}
    for k in H.KINDS[1:]:
        for col in ("n_train", "active"):
            assert np.array_equal(dfs[k][col].to_numpy(), dfs["AM"][col].to_numpy())
    for a in PICK:
        assert int(dfs["AM"]["n_train"].iloc[a]) == len(RL.pool_of("CK", H.stub().D, H.stub().x, a))


def test_features_finite_mask_on_dm_equal_across_kinds():
    assert inclusion_ok()


def inclusion_ok() -> bool:
    """Маска конечных признаков на датах окна M и ctx без отказа — одни и те же у AM, AMT, AMX, AMP."""
    d = H.dates()
    try:
        masks = {}
        for k in H.KINDS:
            f = AW.feat(k).reindex(d)
            masks[k] = np.isfinite(f[["Hc", "Hp", "sc", "sp", "su", "c", "p", "c_m", "p_m"]].to_numpy(float))
            AW.ctx(k, Y)
    except SystemExit:
        return False
    return all(np.array_equal(masks[k], masks["AM"]) for k in H.KINDS) and bool(masks["AM"].all())


def test_mutation_nan_in_amp_features_is_caught(monkeypatch):
    """AM-M16 (уровень входа): у S-AMP в начале окна M NaN вместо календарных часов — маска и ctx различаются."""
    orig = AW.feat

    def mutant(kind):
        f = orig(kind)
        if kind == "AMP":
            f = f.copy()
            f.loc[f.index[f.index >= H.dates()[0]][:120], ["Hc", "Hp"]] = np.nan
        return f
    monkeypatch.setattr(AW, "feat", mutant)
    assert not inclusion_ok()


def test_before_activation_all_kinds_equal_w5g_bitwise_on_y():
    """До 2020-08-03 все ряды ≡ W5-G (слои над cfg8 на той же Y) побитно."""
    a = ACT[0][0]
    ref = None
    for kind in H.KINDS:
        df = run(kind, [a])
        c = AW.ctx(kind, Y)
        lay = CL.layers(c.x, c.x["C"].to_numpy(float), c.gap)
        for col, src in (("F", "F"), ("X1_R", "X1_V"), ("pi", "pi"), ("beta_gap", "beta_gap")):
            assert np.array_equal(df[col].to_numpy()[:a], np.asarray(lay[src], float)[:a])
        assert np.array_equal(df["C"].to_numpy()[:a], df["cfg8"].to_numpy()[:a])
        ref = df if ref is None else ref
        assert np.array_equal(df["F"].to_numpy()[:a], ref["F"].to_numpy()[:a])


def test_amp_with_zero_shift_equals_am_bitwise(monkeypatch):
    """S-AMP при сдвиге 0 = S-AM: единственное различие рядов — признаки; с признаками AM проход AMP побитно тот же."""
    orig = AW.feat
    a = PICK[1]
    base = run("AM", [a])
    monkeypatch.setattr(AW, "feat", lambda k: orig("AM" if k == "AMP" else k))
    assert H.same(H.run("AMP", Y, [a]), base)


def test_amp_actually_differs_from_am_on_real_shift():
    a = PICK[2]
    assert not H.same(run("AM", [a]), run("AMP", [a]), ["gam_c", "gam_p", "th_c0", "th_p0", "th_c1", "th_p1", "C"])


def test_amx_theta_q_zero_when_lambda_zero_and_columns():
    df = run("AMX", [PICK[0]])
    assert "theta_q" in df.columns and all("theta_q" not in run(k, [PICK[0]]).columns for k in ("AM", "AMT", "AMP"))
    z = df[df["lam"] == 0.0]
    assert (z["theta_q"] == 0.0).all() and (z[["gam_c", "gam_p", "th_c0", "th_p0", "th_c1", "th_p1"]] == 0.0).all().all()


def test_amx_uses_calendar_features_and_q22_of_day_d():
    c = AW.ctx("AMX", Y)
    act = pd.read_parquet(AW.AD.ACT_PATH, columns=["q22"])
    assert np.array_equal(c.q, act["q22"].reindex(H.dates()).to_numpy(float)) and np.isfinite(c.q).all()
    assert np.array_equal(AW.feat("AMX")["Hc"].to_numpy(), AW.CF.load_feat()["Hc"].to_numpy(), equal_nan=True)


@pytest.fixture(scope="module")
def full():
    return {k: H.run(k, Y) for k in H.KINDS}


def test_full_walk_75_active_months_and_equal_n_train_in_every_row(full):
    for k, df in full.items():
        mo = df[df["active"]].groupby("refit_R").size()
        assert len(df) == 2198 and len(mo) == 75 and mo.index[0] == pd.Timestamp("2020-08-03"), k
        assert np.array_equal(df["n_train"].to_numpy(), full["AM"]["n_train"].to_numpy()), k
        assert np.array_equal(df["active"].to_numpy(), full["AM"]["active"].to_numpy()), k
        pre = ~df["active"].to_numpy()
        assert np.array_equal(df["C"].to_numpy()[pre], df["cfg8"].to_numpy()[pre]), k


def test_full_walk_y_passes_through_and_f_is_positive_finite(full):
    for df in full.values():
        assert np.array_equal(df["rv"].to_numpy(), Y)
        assert np.isfinite(df["F"]).all() and (df["F"] > 0).all() and np.isfinite(df["C"]).all()
