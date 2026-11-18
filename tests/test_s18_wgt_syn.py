"""W13-GT, тестировщик: синтетика допуска `wgt_syn` (гейты P6, P8, P9, P11; классы № 187/198). Миры, меры и согласованность истины с рабочим путём выпуска; независимый пересчёт всех мер `repeat` из мира.
Seeds — 93400–93499 (повторы допуска и настройки не вызываются). Реальная RV и реальные π, η, α, κ в синтетику не входят (подмена колонок `rck` на мусор не меняет выход)."""
import ast

import numpy as np
import pandas as pd
import pytest

import s18_wgt_helpers as H

K, S = H.K, H.S
PI_A, PI_C, BETA = (0.75, 0.30), (0.25, 0.70), 0.10


def _pi(world, s):
    s = np.asarray(s)
    pi = np.where(s == 0, PI_A[0], PI_A[1])
    if world == "c":
        pi = np.where(np.arange(len(s)) >= 1099, np.where(s == 0, PI_C[0], PI_C[1]), pi)
    return pi


def test_truth_of_positive_worlds_equals_independent_formula():
    i = H.inp()
    for w in ("a", "c", "g_cal", "g_stress", "g_inj"):
        m = S.make(w, i, 2, 93460)
        ps = _pi("c" if w == "c" else "a", i["s"])
        want = np.exp((1 - ps) * np.log(m["Bt"]) + ps * np.log(m["Ct"]) + BETA * i["gap"])
        assert np.max(np.abs(m["Fstar"] / want - 1)) <= 1e-15, w
        assert np.allclose(m["Y"], m["Fstar"] * m["Z"], rtol=1e-15, atol=0)
    assert not np.allclose(S.make("a", i, 2, 93460)["Fstar"], S.make("c", i, 2, 93460)["Fstar"]) and (S.make("a", i, 2, 93460)["Fstar"][:1099] == S.make("c", i, 2, 93460)["Fstar"][:1099]).all()


def test_experts_k1_is_C_bitwise_and_k_power_form():
    i = H.inp()
    B1, C1 = S.experts(i["B"], i["C"], 1)
    assert (B1 == i["B"]).all() and (C1 == i["C"]).all()
    B3, C3 = S.experts(i["B"], i["C"], 3)
    assert np.allclose(C3, i["B"] * (i["C"] / i["B"]) ** 3, rtol=1e-14) and not np.allclose(C3, i["C"])


def test_noise_is_exp_normal_from_seed_and_injections_hit_three_dates():
    i = H.inp()
    n = len(i["B"])
    rng = np.random.default_rng(93461)
    Z = np.exp(0.5 * rng.standard_normal(n) - 0.125)
    assert np.array_equal(S.make("a", i, 2, 93461)["Z"], Z)
    zi = S.make("g_inj", i, 2, 93461)["Z"].copy()
    idx = np.random.default_rng(93461)
    idx.standard_normal(n)
    pick = idx.choice(n, 3, replace=False)
    ratio = zi[pick] / Z[pick]
    assert np.allclose(ratio, [1e8, 1e-8, 1e4], rtol=1e-12) and np.array_equal(np.delete(zi, pick), np.delete(Z, pick))
    for w, kind in (("g_cal", "cal"), ("g_stress", "stress")):
        r2 = np.random.default_rng(93461)
        assert np.array_equal(S.make(w, i, 2, 93461)["Z"], S.IV.noise(r2, n, kind))


@pytest.mark.parametrize("w", ["a", "c", "g_inj"])
def test_control_equals_E1_run_and_walk_bitwise_on_generated_Y(w):
    from models_v2.s15 import de_e1_state as E1
    from models_v2.s16 import x1_w5_gap as W5
    m, c, _ = H.world(w, 93462)
    i = H.inp()
    e1 = E1.run(m["Y"], m["Bt"], m["Ct"], i["s"], i["d"], i["tp"])
    for k in ("pi", "a0", "a1", "eta", "F"):
        assert np.array_equal(c[k] if k != "F" else c["X1"], e1[k], equal_nan=True), k
    wk = W5.walk(i["d"], i["tp"], m["Y"], e1["F"], i["gap"])
    assert np.array_equal(c["F"], wk["F"].to_numpy()) and np.array_equal(c["beta"], wk["beta"].to_numpy(), equal_nan=True)
    on = (i["gap"] == 1) & ~wk["refit_date"].isna().to_numpy()
    assert (c["on"] == on).all() and np.array_equal(c["kappa"], np.where(on, wk["beta"].to_numpy(), 0.0))
    assert (np.where(c["on"], c["X1"] * np.exp(c["kappa"]), c["X1"]) == c["F"]).all()


@pytest.mark.parametrize("w", ["a", "c", "g_inj", "g_stress"])
def test_repeat_measures_are_recomputed_independently_same_level(w):
    """e и Q всех рядов повтора = независимый пересчёт из мира: F^or — выпуск GT при π ≡ π* с тем же κ^syn контроля (урок № 187/198); числитель и знаменатель доли — на одном уровне конечного F."""
    i = H.inp()
    r = S.repeat(i, 2, w, 93463)
    m, c, o = H.world(w, 93463)
    pw = _pi("c" if w == "c" else "a", i["s"])
    iss = lambda pi: H.issue_ind(m["Bt"], m["Ct"], pi, c["kappa"], c["on"])[1]
    V = dict(half=iss(np.full(len(pw), 0.5)), orc=iss(pw), ctrl=c["F"], gt=o["F"])
    V.update({"p%d%d" % ab: iss(np.where(i["s"] == 0, float(ab[0]), float(ab[1]))) for ab in ((0, 0), (0, 1), (1, 0), (1, 1))})
    e = lambda F: float(np.mean((m["Fstar"] / F) - np.log(m["Fstar"] / F) - 1))
    for k, F in V.items():
        kk = "or" if k == "orc" else k
        assert abs(r["e"][kk] - e(F)) <= 1e-12 * max(1.0, abs(e(F))), (w, kk)
        assert abs(r["q"][kk] - float(np.mean(H.ell(m["Y"], F)))) <= 1e-12 * max(1.0, abs(r["q"][kk])), (w, kk)
    assert abs(r["c"] - 100 * (np.mean(H.ell(m["Y"], o["F"])) / np.mean(H.ell(m["Y"], c["F"])) - 1)) < 1e-9
    assert abs(r["q_or"] - float(np.mean(H.ell(m["Z"], np.ones(len(pw)))))) < 1e-12
    assert r["e"]["or"] < r["e"]["half"], "оракул лучше заморозки ⇒ знаменатель доли > 0"
    assert abs(r["dpi"] - np.mean(np.abs(o["pi"] - pw))) < 1e-12 and abs(r["dpi_ctrl"] - np.mean(np.abs(c["pi"] - pw))) < 1e-12 and r["n_diff"] == int((o["pi"] != c["pi"]).sum())
    if w == "c":
        for name, F in (("half", V["half"]), ("gt", V["gt"]), ("or", V["orc"])):
            assert np.allclose(r["eh"][name], (e_(m["Fstar"][:1099], F[:1099]), e_(m["Fstar"][1099:], F[1099:])), rtol=1e-12), name


def e_(Fs, F):
    r = Fs / F
    return float(np.mean(r - np.log(r) - 1))


def test_oracle_is_function_of_issue_at_pi_star_and_equals_truth_without_kappa_gap():
    """F^or = выпуск GT при π ≡ π* и κ^syn; там, где κ^syn = 0 и gap = 0, F^or = F* побитно по формуле (числитель = знаменатель уровней); где on, F^or/F* = e^{κ^syn − β*·gap}."""
    i = H.inp()
    m, c, _ = H.world("a", 93464)
    F_or = K.issue(m["Bt"], m["Ct"], _pi("a", i["s"]), c["kappa"], c["on"])[1]
    ratio = F_or / m["Fstar"]
    same = (c["kappa"] == 0) & (i["gap"] == 0)
    assert np.allclose(ratio[same], 1.0, rtol=1e-14) and (c["on"] | (c["kappa"] == 0)).all()
    assert np.allclose(ratio, np.exp(c["kappa"] - BETA * i["gap"]), rtol=1e-13)
    assert same.sum() > 1000 and c["on"].sum() > 100


def test_null_world_online_control_equals_E1_run_and_walk_and_F_star_is_F_ctrl():
    from models_v2.s15 import de_e1_state as E1
    from models_v2.s16 import x1_w5_gap as W5
    i = H.inp()
    m = S.make("b", i, 2, 93465)
    g = m["online"]
    e1 = E1.run(m["Y"], m["Bt"], m["Ct"], i["s"], i["d"], i["tp"])
    for k in ("pi", "a0", "a1", "eta"):
        assert np.array_equal(g[k], e1[k], equal_nan=True), k
    c = S.ctrl(m["Y"], m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], i["gap"])
    assert np.array_equal(g["beta"], c["beta"], equal_nan=True) and (g["Fstar"] == c["F"]).all() and (m["Fstar"] == c["F"]).all()
    assert np.allclose(m["Y"] / m["Fstar"], m["Z"], rtol=1e-13), "Y = F^ctrl·Z"
    wk = W5.walk(i["d"], i["tp"], m["Y"], e1["F"], i["gap"])
    assert (wk["F"].to_numpy() == g["Fstar"]).all()


def test_null_world_is_sequential_future_noise_does_not_change_past_truth():
    i = H.inp()
    m = S.make("b", i, 2, 93466)
    for p in (300, 1000, 1700):
        D = i["d"][p]
        Z2 = m["Z"].copy()
        Z2[i["d"] > D] *= 3.0
        g2 = S.gen_null_b(m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], i["gap"], Z2)
        le = i["d"] <= D
        assert (g2["Fstar"][le] == m["Fstar"][le]).all() and (g2["Y"][le] == m["online"]["Y"][le]).all() and (g2["pi"][le] == m["online"]["pi"][le]).all()
        assert not (g2["Y"][~le] == m["Y"][~le]).all()
        assert abs(g2["Y"][p] / g2["Fstar"][p] - Z2[p]) < 1e-13 * Z2[p] * 10, "Y_d порождён после F^ctrl_d"


def test_null_world_gt_cannot_add_to_control_known_property_c_is_small_on_average():
    """Свойство нулевого мира (карточка 8.3): по повторам среднее c умеренное (цена шума); печать, не допуск. Здесь — только конечность и знак конструкции Δe(GT − ctrl) = e(gt) − e(ctrl)."""
    r = [S.repeat(H.inp(), 2, "b", s) for s in (93467, 93468)]
    for x in r:
        assert np.isfinite(x["c"]) and abs(x["c"]) < 50 and x["e"]["ctrl"] >= 0 and x["finite"]
        assert x["q"]["gt"] > 0


def _spy_parquet(monkeypatch, keep_rv_nan=True):
    seen, orig = [], pd.read_parquet

    def rp(p, *a, **kw):
        seen.append((str(p), kw.get("columns")))
        df = orig(p, *a, **kw)
        if keep_rv_nan and "rv" in df.columns:
            df = df.assign(rv=np.nan)
        return df
    monkeypatch.setattr(pd, "read_parquet", rp)
    return seen


def test_synthetic_inputs_do_not_read_rv_and_equal_output_with_rv_nan(monkeypatch):
    ref = K.inputs_syn()
    seen = _spy_parquet(monkeypatch)
    got = K.inputs_syn()
    assert seen and all((c is None and "calendar" in p) or (c is not None and "rv" not in c) for p, c in seen), seen
    for k in ref:
        assert np.array_equal(ref[k], got[k]), k
    rck = [c for p, c in seen if "rck" in p]
    assert rck and all(set(c) <= {"d", "t_plus", "C"} for c in rck), "из rck в синтетику — только d, t⁺, C"


@pytest.mark.parametrize("w", ["a", "b", "g_inj"])
def test_synthetic_world_independent_of_real_pi_eta_alpha_kappa_columns_of_rck(tmp_path, monkeypatch, w):
    """Подмена rck на файл с теми же d, t⁺, C и мусором в pi, X1_R, F, beta_gap, refit_date, rv, eta: вход и повтор побитно те же ⇒ реальные π, η, α, κ, RV не читаются (мутанты «истина по реальным π», «κ из rck»)."""
    real = pd.read_parquet(K.RCK)
    rng = np.random.default_rng(93469)
    junk = real.copy()
    for c in junk.columns:
        if c not in ("d", "t_plus", "C"):
            junk[c] = (rng.random(len(junk)) * 3 + 0.1) if str(junk[c].dtype).startswith("float") else junk[c]
    junk["refit_date"] = pd.NaT
    junk["rv"] = np.nan
    p = tmp_path / "rck_junk.parquet"
    junk.to_parquet(p, index=False)
    a = S.repeat(H.inp(), 2, w, 93469)
    monkeypatch.setattr(K, "RCK", p)
    i2 = K.inputs_syn()
    for k, v in H.inp().items():
        assert np.array_equal(v, i2[k]), k
    b = S.repeat(i2, 2, w, 93469)
    assert a["e"] == b["e"] and a["q"] == b["q"] and a["c"] == b["c"] and a["dpi"] == b["dpi"]


def test_static_scan_syn_has_no_real_rv_or_real_state_references():
    tree = ast.parse(H.modpath("syn").read_text(encoding="utf-8"))
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert not names & {"inputs_real", "allow_real_g", "RealRV", "RCK", "read_parquet", "beta_gap_real"}, names & {"inputs_real", "allow_real_g", "RealRV", "RCK", "read_parquet"}
    strs = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    assert not [s for s in strs if s in ("rv", "rck.parquet", "pi_ctrl", "X1_R", "F_ctrl")], strs


def _fake(n, half, orc, ctrl, pure, gt):
    e = dict(half=half, **{"or": orc}, ctrl=ctrl, p00=pure[0], p01=pure[1], p10=pure[2], p11=pure[3], gt=gt)
    return dict(e=e, q=e)


def test_summarize_share_is_ratio_of_means_and_pure_is_best_of_four():
    reps = [_fake(0, 0.40, 0.0, 0.30, (0.5, 0.6, 0.2, 0.7), 0.1), _fake(0, 0.20, 0.10, 0.18, (0.3, 0.4, 0.25, 0.5), 0.15)]
    s = S.summarize(reps)
    half, orc = 0.30, 0.05
    assert s["pure"] == "p10" and abs(s["pure_e"] - 0.225) < 1e-15 and abs(s["share_gt"] - (half - 0.125) / (half - orc)) < 1e-15
    mean_of_ratios = np.mean([(0.40 - 0.1) / 0.40, (0.20 - 0.15) / 0.10])
    assert abs(s["share_gt"] - mean_of_ratios) > 0.05, "отношение средних ≠ среднее отношений (мутант различим)"
    assert abs(s["share_ctrl"] - (half - 0.24) / (half - orc)) < 1e-15 and abs(s["share_pure"] - (half - 0.225) / (half - orc)) < 1e-15
    assert S.pure_best(s["mean"]) == ("p10", 0.225)
    assert S.summarize(reps, "q")["share_gt"] == s["share_gt"]


def test_summarize_zero_denominator_is_nan_not_inf():
    s = S.summarize([_fake(0, 0.2, 0.2, 0.2, (0.2,) * 4, 0.1)])
    assert np.isnan(s["share_gt"]) and np.isnan(s["share_pure"])


@pytest.mark.parametrize("what", ["pi_low", "pi_high", "F_nonpositive", "pi_nan", "F_inf"])
def test_repeat_finite_flag_goes_false_on_violation_of_A_F(monkeypatch, what):
    """A-F по построению: π вне [0,005; 0,995], F ≤ 0 или нечисловой, логит нечисловой ⇒ `finite` = False (подложенный проход GT)."""
    orig = K.pass_

    def bad(*a, **kw):
        o = orig(*a, **kw)
        o = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in o.items()}
        if what == "pi_low":
            o["pi0"][5] = 0.001
        elif what == "pi_high":
            o["pi1"][5] = 0.9999
        elif what == "F_nonpositive":
            o["F"][5] = 0.0
        elif what == "pi_nan":
            o["pi1"][5] = np.nan
        else:
            o["F"][5] = np.inf
        return o
    monkeypatch.setattr(S.K, "pass_", bad)
    assert S.repeat(H.inp(), 2, "a", 93475)["finite"] is False


def test_finite_flag_and_pi_bounds_on_stress_worlds():
    for w, sd in (("g_inj", 93470), ("g_stress", 93471), ("g_cal", 93472), ("a", 93473)):
        r = S.repeat(H.inp(), 2, w, sd)
        assert r["finite"] is True and 0.005 - 1e-12 <= r["pi_lo"] and r["pi_hi"] <= 0.995 + 1e-12 and 0.0 <= r["big"] < 1.0, (w, r["pi_lo"], r["pi_hi"])
    assert S.repeat(H.inp(), 2, "a", 93474, run_gt=False)["c"] != S.repeat(H.inp(), 2, "a", 93474, run_gt=False)["c"], "без GT c = NaN"
    assert "gt" not in S.repeat(H.inp(), 2, "a", 93474, run_gt=False)["e"], "настройка не запускает GT"
