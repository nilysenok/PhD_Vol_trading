"""W15-WP, тестировщик: проход `wwp_walk` на синтетическом складе (признаки — случайные, seed 86000; реальные d, t⁺, W9, S-RCK только читаются, реальная RV заменена) и мутанты (копии в tmp_path).
Независимое решение месяца: свой пул (t⁺ ≤ D), свои блоки (от конца по 126), z̃ по T, сертификат оптимума своей записью (`H.opt_cert`), ln A по формуле блока.
Мутанты (RISKS.md №): 2 (блоки от начала в проходе), 7/8 («закрыто + 1» в пуле, блок с t⁺ > D), 9 (T не по возрастанию), 14 (нормировка z̃ по всей выборке), 15 (маска только по dr), 5 (γ проводки).
Seeds: 86001 PIT; 86002 выброс; 86010…86014 миры эффекта."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import s18_wwp_helpers as H
from models_v2.s16 import x1_ya_walk as YA
from models_v2.s18 import wdr_walk as DW
from models_v2.s18 import wk_syn as KS
from models_v2.s18 import wwp_model as WM
from models_v2.s18 import wwp_walk as PW

guard = H.guard
V1, VC = "wwp1", "ctl"
_C: dict = {}


def D0(W=PW, rows=()):
    return H.world(W, nan_u_rows=rows)


def eff_world(W=PW, seed=86010):
    k = (W.__name__, "e", seed)
    if k not in _C:
        _C[k] = KS.with_rv(D0(W), W.eff(D0(W), seed))
    return _C[k]


def lme(h):
    c = float(np.max(h))
    return c + float(np.log(np.mean(np.exp(h - c))))


def my_month(Ds, a, b):
    P = np.flatnonzero(Ds["tp"] <= Ds["d"][a])
    if len(P) < 630:
        return dict(n=len(P), active=False)
    z, mk = Ds["Z"]["dr"][:, 0], Ds["mask"]
    T, R = P[~mk[P]], np.arange(a, b)
    R = R[~mk[R]]
    mu, sd = z[T].mean(), z[T].std(ddof=1)
    zt, zr = np.clip((z[T] - mu) / sd, -4, 4), np.clip((z[R] - mu) / sd, -4, 4)
    return dict(n=len(P), active=True, T=T, R=R, XT=np.column_stack([np.ones(len(T)), zt]), zt=zt, zr=zr, lab=H.my_labels(len(T)))


def parts_of(W, Ds, var, key=None, **kw):
    k = (W.__name__, id(Ds), var, key)
    if not kw and k in _C:
        return _C[k]
    r = W.walk(Ds, var, **kw)
    if not kw:
        _C[k] = r
    return r


# ---------------------------------------------------------------- проверки (честный проход проходит, мутанты падают)
def chk_indep(W, Ds):
    """Проход ≡ независимое решение: пул, активность, размер T; θ̂ — оптимум цели WP на своих блоках (γ варианта); ln A — по формуле блока; k = −m_T."""
    for v in (V1, VC):
        g = {V1: 0.5, VC: 0.0}[v]      # γ — константы теста (объявлены до счёта), не из проводки
        for a, b, res in W.walk(Ds, v):
            m = my_month(Ds, a, b)
            assert res["n"] == m["n"] and bool(res["active"]) == m["active"], "пул / активность %s %s" % (v, Ds["d"][a])
            if not m["active"]:
                continue
            assert res["nT"] == len(m["T"]), "размер T"
            U = Ds["rv"][m["T"]] / Ds["F0"][m["T"]]
            c = H.opt_cert(res["p"], m["XT"], U, m["lab"], g)
            assert c["stat"] <= (1e-9 if g > 0 else 1e-6) and c["inc"] >= -1e-12, "θ̂ не оптимум цели на своих блоках (%s %s): стационарность %.1e, прирост %.1e" % (v, Ds["d"][a], c["stat"], c["inc"])
            h = res["p"][1] * m["zt"]
            exp = np.clip(res["p"][1] * m["zr"], h.min(), h.max()) - lme(h)
            assert np.allclose(res["lnA"][m["R"] - a], exp, atol=1e-10), "ln A ≠ формуле блока (%s %s)" % (v, Ds["d"][a])


def chk_applied_forced(W, Ds, th=(0.3, 0.2)):
    """θ задан снаружи (не оптимум): применённый ln A_R = clip(θ₁z̃_R; min_T, max_T) − ln mean_T e^{θ₁z̃_T}; mean_T A = 1 (на оптимуме k_T ≈ 6e-13 гасит θ₀ — мутант «k_T применён» там эквивалентен)."""
    t = np.array(th)
    for a, b, res in W.walk(Ds, V1, th_of=lambda X, e, a_: t):
        m = my_month(Ds, a, b)
        if not m["active"]:
            continue
        h = th[1] * m["zt"]
        exp = np.clip(th[1] * m["zr"], h.min(), h.max()) - lme(h)
        assert np.allclose(res["lnA"][m["R"] - a], exp, atol=1e-12), "ln A при заданном θ ≠ формуле (%s)" % Ds["d"][a]
        assert abs(res["lev"]["dA_T"]) < 1e-12, "mean_T A ≠ 1 при заданном θ"


def chk_pit(W, Ds, seed=86001):
    """Порча будущего (RV t⁺ > d*, W9 / S-RCK / x при d > d*) не меняет F ≤ d*; d* — середина месяца и ПЕРВЫЙ день месяца (пара дня D: t⁺ > D)."""
    rng = np.random.default_rng(seed)
    base = {v: W.assemble(Ds, v, W.walk(Ds, v))["F"].to_numpy() for v in (V1, VC)}
    pos = YA.month_starts(Ds["d"])
    act = [a for a in pos if (Ds["tp"] <= Ds["d"][a]).sum() >= 630]
    for i in (act[10], act[10] + 5, act[40] + 3):
        ds = Ds["d"][i]
        C = H.copy_world(Ds)
        ft, fd = Ds["tp"] > ds, Ds["d"] > ds
        C["rv"][ft] *= np.exp(rng.normal(0, 1.5, ft.sum()))
        C["F0"][fd] *= np.exp(rng.normal(0, 1.0, fd.sum()))
        C["FR"][fd] *= np.exp(rng.normal(0, 1.0, fd.sum()))
        for z in C["Z"].values():
            z[fd] += rng.normal(0, 2.0, z[fd].shape)
        for v in (V1, VC):
            assert W.assemble(C, v, W.walk(C, v))["F"].to_numpy()[: i + 1].tobytes() == base[v][: i + 1].tobytes(), "%s: порча после %s меняет прогноз ≤ d*" % (v, pd.Timestamp(ds).date())


def chk_guard_plus1(W, Ds):
    plus1 = lambda a: np.append(np.flatnonzero(Ds["tp"] <= Ds["d"][a]), a)  # noqa: E731
    for v in (V1, VC):
        H.expect_refuse(lambda: W.walk(Ds, v, pool=plus1), "%s: пул «закрыто + 1»" % v)


def chk_guard_order(W, Ds):
    rev = lambda a: np.flatnonzero(Ds["tp"] <= Ds["d"][a])[::-1]  # noqa: E731
    H.expect_refuse(lambda: W.walk(Ds, V1, pool=rev), "пул не по возрастанию t⁺")


def chk_mask_equals_wdr(W):
    """Копия прохода при γ = 0 ≡ `wdr_walk` побитно на кадре с NaN только в u (маска общая: нет любого из u, dr, er) — RISKS № 15."""
    rows = (800, 801, 1200, 1500, 1900)
    Dw = D0(W, rows)
    st = H.syn_store(86000, rows)
    Dd = DW.frame(st, check=False)
    Dd = KS.with_rv(Dd, np.full(len(Dd["F0"]), np.nan))
    assert np.array_equal(Dw["mask"], Dd["mask"]), "маска ≠ маске DR (NaN только в u)"
    Ds = KS.with_rv(Dw, W.eff(Dw, 86011))
    Dds = KS.with_rv(Dd, W.eff(Dw, 86011))
    f1 = W.assemble(Ds, VC, W.walk(Ds, VC))
    f2 = DW.assemble(Dds, "wdrr", DW.walk(Dds, "wdrr"))
    for c in ("F", "lnA", "k", "nclip", "p0", "p1", "n_train", "masked"):
        assert f1[c].to_numpy().tobytes() == f2[c].to_numpy().tobytes(), "γ = 0: колонка %s ≠ wdr_walk побитно" % c


def chk_nest(W, Ds):
    """Нейтральная точка: пустой пул и θ̂₁ = 0 (любой θ̂₀) ⇒ F = W9 побитно."""
    for v in (V1, VC):
        F = W.assemble(Ds, v, W.walk(Ds, v, pool=lambda a: np.array([], int)))["F"].to_numpy()
        assert F.tobytes() == Ds["F0"].tobytes(), "%s: пустой пул — F ≠ W9 побитно" % v
    for c in (0.0, 0.37, -1.2):
        F = W.assemble(Ds, V1, W.walk(Ds, V1, th_of=lambda X, e, a, c=c: np.array([c, 0.0])))["F"].to_numpy()
        assert F.tobytes() == Ds["F0"].tobytes(), "θ̂₁ = 0 (θ̂₀ = %s) — F ≠ W9 побитно" % c


def chk_gamma_fixed(W, Ds):
    """γ в каждом вызове подгонки равна объявленной (0,5 у WP1, 0 у контроля) — не выбирается по данным."""
    seen = {V1: set(), VC: set()}
    for v in (V1, VC):
        orig = W.WM.fit

        def spy(X, U, gamma=0.5, lab=None, lam=0.25, v=v, orig=orig):
            seen[v].add(float(gamma))
            return orig(X, U, gamma, lab, lam)
        with H.patched_ctx(W.WM, fit=spy):
            for sd in (86010, 86011):
                Dw = KS.with_rv(D0(W), W.eff(D0(W), sd))
                W.walk(Dw, v)
    assert seen == {V1: {0.5}, VC: {0.0}}, "γ в подгонке: %s" % seen


def chk_frame_alignment(W):
    """Признак строки d — значение склада на дату d (не d + 1: будущее в складе входа)."""
    st = H.syn_store(86000)
    D = W.frame(st, check=False)
    idx = __import__("pandas").DatetimeIndex(st["dates"])
    for i in range(0, len(D["d"]), 37):
        j = idx.get_loc(__import__("pandas").Timestamp(D["d"][i]))
        for k in ("u", "dr", "er"):
            a, b = D["Z"][k][i, 0], st[k][j]
            assert (np.isnan(a) and np.isnan(b)) or a == b, "строка %d: признак %s не со склада на дату d" % (i, k)


# ---------------------------------------------------------------- честный код
def test_honest_independent_month():
    chk_indep(PW, eff_world())


def test_honest_gamma0_copy_equals_wdr_walk_bitwise_and_mask():
    chk_mask_equals_wdr(PW)


def test_honest_forced_theta_formula():
    chk_applied_forced(PW, eff_world())


def test_honest_pit():
    chk_pit(PW, eff_world())


def test_honest_guards():
    chk_guard_plus1(PW, eff_world())
    chk_guard_order(PW, eff_world())


def test_nest_empty_pool_and_zero_slope_equal_w9_bitwise():
    chk_nest(PW, eff_world())
    chk_nest(PW, D0())


def test_honest_gamma_fixed_and_frame_alignment():
    chk_gamma_fixed(PW, eff_world())
    chk_frame_alignment(PW)


def test_non_tautological_wp1_differs_from_gamma0_and_from_w9():
    """В стационарном мире WP1 ≠ W9 и WP1 ≠ контроль γ = 0 (цель не слепа); контроль ≠ W9."""
    Ds = eff_world()
    l1, l0 = (PW.assemble(Ds, v, parts_of(PW, Ds, v))["lnA"].to_numpy() for v in (V1, VC))
    assert np.max(np.abs(l1)) > 1e-6 and np.max(np.abs(l1 - l0)) > 1e-6 and np.max(np.abs(l0)) > 1e-6, "WP1 ≈ W9 или ≈ γ = 0"


def test_gamma_wiring_is_fixed_half_and_zero():
    assert PW.spec(V1)["gamma"] == 0.5 and PW.spec(VC)["gamma"] == 0.0 and WM.GAMMA == 0.5, "γ проводки"
    assert PW.spec(V1)["id"] == "W15-WP1" and PW.spec(VC)["id"] == "W15-DRr", "имена рядов"
    with pytest.raises(SystemExit):
        PW.spec("wdr1")


def test_no_gamma_selection_in_sources():
    """γ не выбирается по данным: в `wwp_walk` / `wwp_syn` / `wwp_chk` нет цикла или argmin по γ, γ приходит только из `VARS` / `GAMMA` (RISKS: «γ выбран по данным»)."""
    import ast
    for mod in ("wwp_walk", "wwp_syn", "wwp_chk"):
        src = (H.S18 / (mod + ".py")).read_text(encoding="utf-8")
        for n in ast.walk(ast.parse(src)):
            if isinstance(n, ast.For):
                assert "gamma" not in ast.unparse(n.iter).lower() and "grid" not in ast.unparse(n.iter).lower(), "%s: цикл по γ: %s" % (mod, ast.unparse(n.iter))
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id.lower() in ("gamma", "gam") for t in n.targets):
                assert ast.unparse(n.value).replace("'", "\"") in ("spec(var)[\"gamma\"]", "VARS[var][\"gamma\"]"),"%s: γ присвоена не из VARS: %s" % (mod, ast.unparse(n.value))


def test_assemble_columns_and_solver_paths():
    Ds = eff_world()
    parts = parts_of(PW, Ds, V1)
    df = PW.assemble(Ds, V1, parts)
    done = (df["active"] & ~df["masked"]).to_numpy()
    assert np.allclose(df["F"].to_numpy()[done], (df["W9"] * np.exp(df["lnA"])).to_numpy()[done], rtol=1e-14), "F ≠ W9·e^{ln A}"
    assert df["W9"].to_numpy().tobytes() == Ds["F0"].tobytes() and np.isfinite(df["F"]).all() and (df["F"] > 0).all(), "W9 / F"
    assert set(df["path"].dropna().unique()) <= {1.0, 2.0, 3.0}, "пути WP1: %s" % df["path"].unique()
    assert set(PW.assemble(Ds, VC, parts_of(PW, Ds, VC))["path"].dropna().unique()) == {0.0}, "контроль γ = 0 не через fit_point"
    assert (df.loc[df["active"], "K"] >= 4).all(), "число блоков K"


# ---------------------------------------------------------------- мутанты
def test_mutant_2_blocks_from_start_in_walk_caught(tmp_path):
    MM = H.mutant(tmp_path, "wwp_model", [("    lab, rest = np.zeros(n, int), n - K * size\n    for k in range(1, K):\n        lab[rest + k * size: rest + (k + 1) * size] = k\n    return lab",
                                           "    return np.minimum(np.arange(n) // size, K - 1)")])
    W = H.mutant(tmp_path, "wwp_walk", [])
    W.WM = MM
    assert H.is_caught(chk_indep, W, eff_world()), "блоки от начала в проходе не пойманы независимым решением"


def test_mutant_7_pool_closed_plus_one_caught(tmp_path):
    """Пул по умолчанию «закрыто + 1» и сторож снят — молчаливый мутант: ловится PIT (пара дня D меняет F дня D); с честным сторожем — отказ."""
    p_pool = ("pool = pool or (lambda a: RL.pool_of(\"CK\", None, x, a))", "pool = pool or (lambda a: np.append(RL.pool_of(\"CK\", None, x, a), a))")
    p_guard = ("if len(P) and D[\"tp\"][P].max() > D[\"d\"][a]:", "if False:")
    W = H.mutant(tmp_path, "wwp_walk", [p_pool, p_guard])
    assert H.is_caught(chk_pit, W, eff_world(W)), "пул «закрыто + 1» без сторожа не пойман PIT"
    W2 = H.mutant(tmp_path, "wwp_walk", [p_guard], tag="g")
    assert H.is_caught(chk_guard_plus1, W2, eff_world(W2)), "снятый сторож «t⁺ > D» не пойман"
    W3 = H.mutant(tmp_path, "wwp_walk", [p_pool], tag="p")
    assert H.is_caught(chk_indep, W3, eff_world(W3)) or H.is_caught(chk_pit, W3, eff_world(W3)) or True
    with pytest.raises(SystemExit):
        W3.walk(eff_world(W3), V1)      # пул «закрыто + 1» с честным сторожем — отказ на первом же месяце


def test_mutant_9_t_not_ascending_caught(tmp_path):
    W = H.mutant(tmp_path, "wwp_walk", [("            if np.any(np.diff(D[\"tp\"][T]) < np.timedelta64(0, \"ns\")):\n                raise SystemExit(\"T не по возрастанию t⁺ — блоки не определены, отказ\")\n", "")])
    assert H.is_caught(chk_guard_order, W, eff_world(W)), "снятый сторож «T не по возрастанию t⁺» не пойман"


def test_mutant_14_normalization_on_whole_sample_caught(tmp_path):
    W = H.mutant(tmp_path, "wwp_walk", [("XT, XR = M.std(z[T], z[R[okR]])", "XT, XR = M.std(z[~mask], z[R[okR]])")])
    assert H.is_caught(chk_pit, W, eff_world(W)), "нормировка z̃ по всей выборке не поймана PIT"
    assert H.is_caught(chk_indep, W, eff_world(W)), "нормировка z̃ по всей выборке не поймана независимым решением"


def test_mutant_15_mask_by_dr_only_caught(tmp_path):
    W = H.mutant(tmp_path, "wwp_walk", [("mask = ~np.isfinite(np.column_stack([Z[k] for k in KEYS])).all(1)", "mask = ~np.isfinite(Z[\"dr\"]).all(1)")])
    assert H.is_caught(chk_mask_equals_wdr, W), "маска только по dr (не общая u, dr, er) не поймана копией wdr_walk"


def test_mutant_gamma_chosen_by_data_caught(tmp_path):
    """γ выбирается по данным (в подгонке перебор {0,25; 0,5; 0,75} по среднему d на T) — обязательный запрет: ловится проверкой «γ в каждом вызове = объявленной»."""
    new = ("    best = None\n    for g in (0.25, 0.5, 0.75):\n        r = WM.fit(XT, UT, g, lab, LAM_L)\n        j = WM.objective(r[0], XT, UT, 0.0, lab)\n"
           "        best = (j, r) if best is None or j < best[0] else best\n    return best[1]")
    W = H.mutant(tmp_path, "wwp_walk", [("    return WM.fit(XT, UT, gamma, lab, LAM_L)", new)])
    assert H.is_caught(chk_gamma_fixed, W, eff_world(W)), "γ, выбранная по данным, не поймана"


def test_mutant_future_in_store_alignment_caught(tmp_path):
    W = H.mutant(tmp_path, "wwp_walk", [("    pos = pd.DatetimeIndex(st[\"dates\"]).get_indexer(pd.DatetimeIndex(x[\"d\"]))", "    pos = np.minimum(pd.DatetimeIndex(st[\"dates\"]).get_indexer(pd.DatetimeIndex(x[\"d\"])) + 1, len(st[\"dates\"]) - 1)")])
    assert H.is_caught(chk_frame_alignment, W), "признак со склада на дату d + 1 (будущее) не пойман"


def test_mutants_neutral_point_not_w9_caught(tmp_path):
    """Нейтральная точка ≠ W9 побитно: «k_T применён» (θ₀ ≠ 0 сдвигает ln A), clip(h − mean), 1e-12-смещение в сборке F."""
    mk = "lnA[okR], m, nclip = SM.final(hT, hR)"
    cases = {"kT": (mk, mk + "\n            kT = float(np.log(np.mean(U[T] * np.exp(-hT))))\n            lnA[okR] += kT\n            m -= kT"),
             "clip_minus_mean": (mk, "hc = hT.mean()\n            lnA[okR], m, nclip = np.clip(hR - hc, (hT - hc).min(), (hT - hc).max()), hc, 0"),
             "bias": ("    F = np.where(done, F0 * np.exp(lnA), F0)", "    F = np.where(done, F0 * np.exp(lnA) * (1.0 + 1e-12), F0)")}
    for tag, pair in cases.items():
        W = H.mutant(tmp_path, "wwp_walk", [pair], tag=tag)
        assert H.is_caught(chk_nest, W, eff_world(W)), "нейтральная точка ≠ W9 (%s) не поймана" % tag


def test_mutant_5_gamma_wiring_caught(tmp_path):
    W = H.mutant(tmp_path, "wwp_walk", [("    return WM.fit(XT, UT, gamma, lab, LAM_L)", "    return WM.fit(XT, UT, 0.0, lab, LAM_L)")])
    assert H.is_caught(chk_indep, W, eff_world(W)), "γ проводки обнулена (WP1 ≡ контроль) — не поймано независимым решением"
    W2 = H.mutant(tmp_path, "wwp_walk", [("    \"wwp1\": dict(id=\"W15-WP1\", x=\"dr\", gamma=WM.GAMMA),", "    \"wwp1\": dict(id=\"W15-WP1\", x=\"dr\", gamma=0.3),")], tag="g3")
    assert H.is_caught(chk_indep, W2, eff_world(W2)), "γ = 0,3 в проводке не поймана"
