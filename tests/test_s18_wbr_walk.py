"""W15-BR, тестировщик: проход `wbr_walk` на синтетическом складе (признаки xb, xp, xw — случайные, seed 85800; реальные d, t⁺, W9, S-RCK только читаются, RV заменена) и мутанты (копии в tmp_path).
Независимое решение месяца: свой пул (t⁺ ≤ D), z̃ по T, цель mean[U e^{−θ₀−θ₁z̃} + θ₀ + θ₁z̃] + 0,25 θ₁² (свой BFGS + Ньютон), ln A по формуле блока; побитная сверка копии с `wdr_walk.walk` (G6).
Seeds: 85801 PIT, 85802 выброс, 85810…85814 нуль, 85820…85824 эффект. Допуск 95800…95899 не вызывается; боевые выходы / склад / реестр не трогаются."""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

import s18_wbr_helpers as H
from models_v2.s16 import x1_ya_walk as YA
from models_v2.s18 import wbr_walk as BW
from models_v2.s18 import wdr_walk as DRW
from models_v2.s18 import wk_syn as KS

guard = H.guard
CAUGHT = H.CAUGHT
VARS, KEY = ("wbr1", "wbrp", "wbrw"), {"wbr1": "b", "wbrp": "p", "wbrw": "w"}
VMAP = {"wbr1": "wdr1", "wbrp": "wdrr", "wbrw": "wdre"}
_C: dict = {}


def D0():
    if "D" not in _C:
        _C["D"] = H.world(BW)
    return _C["D"]


def eff_world(seed=85820, key="b"):
    k = ("e", seed, key)
    if k not in _C:
        _C[k] = KS.with_rv(D0(), BW.eff(D0(), seed, key))
    return _C[k]


def outlier_world():
    if "o" not in _C:
        Ds = H.copy_world(eff_world(85802))
        i = YA.month_starts(Ds["d"])[60] + 4
        for z in Ds["Z"].values():
            z[i] = 1e3
        _C["o"] = Ds
    return _C["o"]


def lme(h):
    c = float(np.max(h))
    return c + float(np.log(np.mean(np.exp(h - c))))


def my_month(Ds, var, a, b):
    P = np.flatnonzero(Ds["tp"] <= Ds["d"][a])
    if len(P) < 630:
        return dict(n=len(P), active=False)
    z = Ds["Z"][KEY[var]][:, 0]
    mk = ~np.isfinite(np.column_stack([Ds["Z"][k][:, 0] for k in ("b", "p", "w")])).all(1)
    T, R = P[~mk[P]], np.arange(a, b)
    R = R[~mk[R]]
    mu, sd = z[T].mean(), z[T].std(ddof=1)
    zt, zr = np.clip((z[T] - mu) / sd, -4, 4), np.clip((z[R] - mu) / sd, -4, 4)
    U = Ds["rv"][T] / Ds["F0"][T]
    f = lambda t: float(np.mean(U * np.exp(-(t[0] + t[1] * zt)) + t[0] + t[1] * zt) + 0.25 * t[1] ** 2)  # noqa: E731
    t = minimize(f, np.zeros(2), method="BFGS", options=dict(gtol=1e-11)).x
    for _ in range(4):       # шаги Ньютона
        q = U * np.exp(-(t[0] + t[1] * zt))
        g = np.array([1 - q.mean(), np.mean(zt * (1 - q)) + 0.5 * t[1]])
        Hs = np.array([[q.mean(), np.mean(zt * q)], [np.mean(zt * q), np.mean(zt * zt * q) + 0.5]])
        t = t - np.linalg.solve(Hs, g)
    h = t[1] * zt
    return dict(n=len(P), active=True, T=T, R=R, th=t, nT=len(T), lnA=np.clip(t[1] * zr, h.min(), h.max()) - lme(h), m=lme(h))


def a_indep(W):
    for Ds in (eff_world(), outlier_world()):
        for v in VARS:
            for a, b, res in W.walk(Ds, v):
                m = my_month(Ds, v, a, b)
                assert res["n"] == m["n"] and bool(res["active"]) == m["active"], "пул / активность %s месяц %s" % (v, Ds["d"][a])
                if not m["active"]:
                    continue
                assert res["nT"] == m["nT"], "размер T"
                assert np.allclose(res["p"], m["th"], atol=1e-6), "θ̂ ≠ независимому: %s %s" % (res["p"], m["th"])
                assert np.allclose(res["lnA"][m["R"] - a], m["lnA"], atol=1e-6), "ln A ≠ независимому (%s %s)" % (v, Ds["d"][a])
                assert abs(res["k"] + m["m"] + m["th"][0]) < 1e-8, "k ≠ −ln mean_T e^{Xθ}"


def a_copy(W):
    """G6: проход BR = проход DR (`wdr_walk.walk`, форма DRr) побитно на одном входе: месяцы, θ̂, ln A, sha входов, показатели уровня, F."""
    for Ds in (eff_world(), outlier_world()):
        Dd = dict(Ds, Z={"u": Ds["Z"]["b"], "dr": Ds["Z"]["p"], "er": Ds["Z"]["w"]})
        for v, dv in VMAP.items():
            pa, pb = W.walk(Ds, v), DRW.walk(Dd, dv)
            assert len(pa) == len(pb) == 106, "число месяцев"
            for (a1, b1, r1), (a2, b2, r2) in zip(pa, pb):
                assert (a1, b1) == (a2, b2), "границы месяцев"
                for k in ("active", "n", "nT", "nclip", "nzclip", "sha"):
                    assert r1[k] == r2[k], "%s: поле %s ≠ DR (месяц %s)" % (v, k, Ds["d"][a1])
                assert np.array_equal(r1["p"], r2["p"], equal_nan=True) and (r1["lnA"] is None) == (r2["lnA"] is None), "%s: θ̂ ≠ DR побитно" % v
                assert np.array_equal(np.asarray(r1["k"]), np.asarray(r2["k"]), equal_nan=True), "k ≠ DR"
                if r1["lnA"] is not None:
                    assert r1["lnA"].tobytes() == r2["lnA"].tobytes(), "%s: ln A ≠ DR побитно (месяц %s)" % (v, Ds["d"][a1])
                    assert np.array_equal(np.array(list(r1["lev"].values())), np.array(list(r2["lev"].values())), equal_nan=True), "показатели уровня ≠ DR"
            f1, f2 = W.assemble(Ds, v, pa), DRW.assemble(Dd, dv, pb)
            assert list(f1.columns) == list(f2.columns) and all(f1[c].to_numpy().tobytes() == f2[c].to_numpy().tobytes() for c in f1.columns if f1[c].dtype != object), "%s: assemble ≠ DR" % v


def a_forced_theta(W):
    """θ̂ задан снаружи (не оптимум): на оптимуме k_T ≈ 6e-13 (θ₀ его гасит) — мутант «k_T применён» там эквивалентен, поэтому проверка вне оптимума."""
    Ds = eff_world()
    for v in VARS:
        for a, b, res in W.walk(Ds, v, th_of=lambda X, e, a_: np.array([0.3, 0.2])):
            m = my_month(Ds, v, a, b)
            if not m["active"]:
                continue
            P = np.flatnonzero(Ds["tp"] <= Ds["d"][a])
            T, okR, XT, XR = W.month(Ds, v, a, b, P)
            h = 0.2 * XT[:, 1]
            exp = np.clip(0.2 * XR[:, 1], h.min(), h.max()) - lme(h)
            assert np.allclose(res["lnA"][okR], exp, atol=1e-12), "ln A при заданном θ ≠ формуле (%s, %s)" % (v, Ds["d"][a])
            assert abs(res["lev"]["dA_T"]) < 1e-12, "mean_T A ≠ 1 при заданном θ"


FORCED = lambda X, e, a: np.array([0.3, 0.2])  # noqa: E731


def a_level(W):
    Ds = eff_world()
    for v in VARS:
        assert not W.SW._prop_bad(Ds, W.walk(Ds, v)), "свойство mean_T A = 1 (оптимум): %s" % W.SW._prop_bad(Ds, W.walk(Ds, v))[:2]
        assert not W.SW._prop_bad(Ds, W.walk(Ds, v, th_of=FORCED)), "свойство mean_T A = 1 (θ задан)"


def a_level_gate_a(W):
    """D1 (№ 205): ворота свойства уровня видят подмену строки применения: мутант (а) clip(h − mean_T h) обязан давать непустой `_prop_bad` (применяется к мутантной копии)."""
    Ds = eff_world()
    assert W.SW._prop_bad(Ds, W.walk(Ds, "wbr1")), "ворота mean_T A = 1 слепы к мутанту (а) в строке применения"


def a_level_gate_k(W):
    Ds = eff_world()
    assert W.SW._prop_bad(Ds, W.walk(Ds, "wbr1", th_of=FORCED)), "ворота mean_T A = 1 слепы к «k_T применён» (θ задан)"


def a_nest(W):
    for Ds in (D0(), eff_world()):
        for v in VARS:
            F = W.assemble(Ds, v, W.walk(Ds, v, pool=lambda a: np.array([], int)))["F"].to_numpy()
            assert F.tobytes() == Ds["F0"].tobytes(), "%s: пустой пул — F ≠ W9 побитно" % v
    Ds = eff_world()
    for v in VARS:
        for c in (0.0, 0.37, -1.2):
            F = W.assemble(Ds, v, W.walk(Ds, v, th_of=lambda X, e, a, c=c: np.array([c, 0.0])))["F"].to_numpy()
            assert F.tobytes() == Ds["F0"].tobytes(), "%s: θ̂₁ = 0 (θ̂₀ = %s) — F ≠ W9 побитно" % (v, c)


def a_guard(W):
    Ds = eff_world()
    plus1 = lambda a: np.append(np.flatnonzero(Ds["tp"] <= Ds["d"][a]), a)  # noqa: E731
    for v in VARS:
        H.expect_refuse(lambda: W.walk(Ds, v, pool=plus1), "%s: пул «закрыто + 1»" % v)


def a_boundary(W):
    Ds = eff_world()
    for n_pool, act in ((629, False), (630, True)):
        parts = W.walk(Ds, "wbr1", pool=lambda a, n=n_pool: np.flatnonzero(Ds["tp"] <= Ds["d"][a])[:n])
        last = [r for a, b, r in parts if r["n"] == n_pool]
        assert last and all(bool(r["active"]) == act for r in last), "граница включения: пул %d, active ожидается %s" % (n_pool, act)
        if not act:
            assert W.assemble(Ds, "wbr1", parts)["F"].to_numpy().tobytes() == Ds["F0"].tobytes(), "неактивные месяцы: F ≠ W9"


def a_mask(W):
    Ds = eff_world()
    assert Ds["mask"][2000] and np.isfinite(Ds["Z"]["b"][2000, 0]) and np.isfinite(Ds["Z"]["p"][2000, 0]) and not np.isfinite(Ds["Z"]["w"][2000, 0]), "стенд: строка 2000 — NaN только в x_w"
    for v in VARS:
        parts = W.walk(Ds, v)
        df = W.assemble(Ds, v, parts)
        mk = df["masked"].to_numpy()
        assert mk[2000] and mk[:40].all(), "маска общая: строка без любого из трёх x — маска для всех рядов (%s)" % v
        assert mk.sum() == Ds["mask"].sum(), "маска"
        assert df["F"].to_numpy()[mk].tobytes() == Ds["F0"][mk].tobytes() and (df["lnA"].to_numpy()[mk] == 0).all(), "строки маски: F ≠ W9 копией"
        for a, b, r in parts:
            if r["active"]:
                P = np.flatnonzero(Ds["tp"] <= Ds["d"][a])
                assert r["nT"] == int((~Ds["mask"][P]).sum()), "маска не исключена из T"


def a_keys(W):
    Ds = eff_world()
    base = {v: W.assemble(Ds, v, W.walk(Ds, v))["F"].to_numpy().tobytes() for v in VARS}
    assert len(set(base.values())) == 3, "три ряда не различаются"
    for chg, same in (("w", ("wbr1", "wbrp")), ("p", ("wbr1", "wbrw")), ("b", ("wbrp", "wbrw"))):
        C = H.copy_world(Ds)
        C["Z"][chg] = C["Z"][chg] * 1.7 + 0.3 * np.sin(np.arange(len(C["d"])))[:, None]
        for v in same:
            assert W.assemble(C, v, W.walk(C, v))["F"].to_numpy().tobytes() == base[v], "%s зависит от входа %s" % (v, chg)


def a_assemble(W):
    Ds = eff_world()
    for v in VARS:
        parts = W.walk(Ds, v)
        df = W.assemble(Ds, v, parts)
        done = (df["active"] & ~df["masked"]).to_numpy()
        assert np.allclose(df["F"].to_numpy()[done], (df["W9"] * np.exp(df["lnA"])).to_numpy()[done], rtol=1e-14), "F ≠ W9·e^{ln A}"
        assert (df["W9"].to_numpy().tobytes() == Ds["F0"].tobytes()) and np.isfinite(df["F"]).all() and (df["F"] > 0).all(), "W9 / F"
        a = parts[40][0]
        assert pd.Timestamp(df["refit"].iloc[a + 1]) == pd.Timestamp(Ds["d"][a]), "дата переоценки"
        ths = np.concatenate([np.full(b_ - a_, r["p"][1]) for a_, b_, r in parts])
        assert np.array_equal(df["p1"].to_numpy(), ths, equal_nan=True), "колонка p1 ≠ наклону месяца"
        assert df["x"].to_numpy().tobytes() == Ds["Z"][KEY[v]][:, 0].tobytes(), "колонка x ≠ входу ряда"


def a_improves(W):
    q0 = q1 = 0.0
    for sd in (85820, 85821, 85822):
        Ds = eff_world(sd)
        df = W.assemble(Ds, "wbr1", W.walk(Ds, "wbr1"))
        a = (df["active"] & ~df["masked"]).to_numpy()
        q0 += KS.qlike(Ds["rv"][a], Ds["F0"][a])
        q1 += KS.qlike(Ds["rv"][a], df["F"].to_numpy()[a])
    assert q1 < q0, "в мире эффекта по x_b процедура не лучше W9 (%.5f ≥ %.5f)" % (q1, q0)


def a_null(W):
    cost = []
    for sd in range(85810, 85815):
        Ds = KS.with_rv(D0(), KS.null(D0(), sd))
        df = W.assemble(Ds, "wbr1", W.walk(Ds, "wbr1"))
        a = (df["active"] & ~df["masked"]).to_numpy()
        cost.append(100 * (KS.qlike(Ds["rv"][a], df["F"].to_numpy()[a]) / KS.qlike(Ds["rv"][a], Ds["F0"][a]) - 1))
    assert np.mean(cost) <= 0.5, "B8 на нуле %.3f %% > 0,50" % np.mean(cost)


def a_pit(W):
    Ds, rng = eff_world(85801), np.random.default_rng(85801)
    base = {v: W.assemble(Ds, v, W.walk(Ds, v))["F"].to_numpy() for v in VARS}
    pos = YA.month_starts(Ds["d"])
    act = [a for a in pos if (Ds["tp"] <= Ds["d"][a]).sum() >= 630]
    for i in (act[10] + 5, act[40] + 3):
        ds = Ds["d"][i]
        C = H.copy_world(Ds)
        ft, fd = Ds["tp"] > ds, Ds["d"] > ds
        C["rv"][ft] *= np.exp(rng.normal(0, 1.5, ft.sum()))
        C["F0"][fd] *= np.exp(rng.normal(0, 1.0, fd.sum()))
        C["FR"][fd] *= np.exp(rng.normal(0, 1.0, fd.sum()))
        for z in C["Z"].values():
            z[fd] += rng.normal(0, 2.0, z[fd].shape)
        for v in VARS:
            assert W.assemble(C, v, W.walk(C, v))["F"].to_numpy()[: i + 1].tobytes() == base[v][: i + 1].tobytes(), "%s: порча после %s меняет прогноз ≤ d*" % (v, pd.Timestamp(ds).date())


def a_pair_sens(W):
    Ds = eff_world(85801)
    pos = YA.month_starts(Ds["d"])
    a = [x for x in pos if (Ds["tp"] <= Ds["d"][x]).sum() >= 630][30]
    P = np.flatnonzero(Ds["tp"] <= Ds["d"][a])
    j = int(P[np.argmax(Ds["tp"][P])])
    b = [y for x, y in zip(pos, pos[1:] + [len(Ds["d"])]) if x == a][0]
    base = W.assemble(Ds, "wbr1", W.walk(Ds, "wbr1"))["F"].to_numpy()[a:b].tobytes()
    seen = {}
    for what, key in (("RV", "rv"), ("W9", "F0"), ("S-RCK", "FR")):
        C = H.copy_world(Ds)
        C[key][j] *= 50.0
        seen[what] = W.assemble(C, "wbr1", W.walk(C, "wbr1"))["F"].to_numpy()[a:b].tobytes() != base
    C = H.copy_world(Ds)
    C["Z"]["b"][j] += 3.0
    seen["x"] = W.assemble(C, "wbr1", W.walk(C, "wbr1"))["F"].to_numpy()[a:b].tobytes() != base
    assert seen == {"RV": True, "W9": True, "S-RCK": False, "x": True}, "чувствительность к паре пула: %s" % seen


def a_consts(W):
    assert (W.LAM_L, W.BETA, W.NP) == (0.25, 0.10, 2), "постоянные"
    assert {k: (v["id"], v["x"]) for k, v in W.VARS.items()} == {"wbr1": ("W15-BR1", "b"), "wbrp": ("W15-BRp", "p"), "wbrw": ("W15-BRw", "w")}, "VARS"
    assert W.KEYS == {"b": "xb", "p": "xp", "w": "xw"} and (W.PRE_NULL, W.PRE_EFF) == (84800, 84801), "KEYS / seeds проверок"
    assert W.STORE_SHA == "2a2bf5f0bb1f850e499272f56f843c12768964c76137baa6d7321bf7fc3d211b" and W.W9_SHA == "4e62699af63a764038a6659007b06ba20f4f5b9a95138272fb9bc4254eb42313", "sha"


def a_frame_store_sha(W):
    st = H.syn_store()
    st.update({k: np.zeros(len(st["dates"])) for k in W.WBD.ARR if k not in st})      # полный набор ключей склада — отказ именно по sha, не по KeyError
    H.expect_refuse(lambda: W.frame(st, check=True), "frame со складом другого sha")


def a_frame_mask(W):
    """Маска строится в `frame`: общая для трёх рядов — NaN хотя бы в одном x (строка 2000: NaN только в x_w); подстановок нет."""
    D = W.frame(H.syn_store(), check=False)
    exp = ~np.isfinite(np.column_stack([D["Z"][k][:, 0] for k in ("b", "p", "w")])).all(1)
    assert np.array_equal(D["mask"], exp) and D["mask"][2000] and D["mask"][:40].all() and D["mask"].sum() == exp.sum(), "маска ≠ «NaN хотя бы в одном из трёх x»"
    assert D["Z"]["b"].shape == (len(D["d"]), 1) and np.isnan(D["Z"]["w"][2000, 0]), "подстановка в Z (ffill / ноль)"


def a_oracle(W):
    Ds = D0()
    for key in ("b", "p", "w"):
        g = W.g_eff(Ds, key)
        ok = ~Ds["mask"]
        assert abs(np.mean(np.exp(g[ok])) - 1) < 1e-12 and (g[~ok] == 0).all(), "g_eff: mean e^g ≠ 1 или маска"
        assert np.array_equal(W.oracle(Ds, key), Ds["F0"] * np.exp(g)), "oracle ≠ W9·e^g"
    assert np.array_equal(W.eff(Ds, 85830, "b"), W.eff(Ds, 85830, "b")) and not np.array_equal(W.eff(Ds, 85830, "b"), W.eff(Ds, 85831, "b")), "eff: seed"
    assert not np.array_equal(W.g_eff(Ds, "b"), W.g_eff(Ds, "w")), "g_eff не зависит от ключа"


def a_cli(W, tmp):
    f = getattr(W, "__file_copy__", None) or H.S18 / "wbr_walk.py"
    r = subprocess.run([sys.executable, "-W", "ignore", str(f), "--bogus"], capture_output=True, text=True, cwd=H.ROOT, env=dict(__import__("os").environ, PYTHONPATH=str(H.ROOT)), timeout=300)
    assert r.returncode == 2 and "W15-BR" in r.stdout, "CLI без __main__: rc %d" % r.returncode


A_FIN = "lnA[okR], m, nclip = SM.final(hT, hR)"
POOL_ANCH = 'pool = pool or (lambda a: RL.pool_of("CK", None, x, a))'
PLUS1 = 'pool = pool or (lambda a: np.append(RL.pool_of("CK", None, x, a), a))'
MON = {
    "BRw-m01_zakryto_plus1_po_umolchaniyu": ([(POOL_ANCH, PLUS1)], (a_indep, a_guard)),
    "BRw-m02_zakryto_plus1_i_storozh_snyat": ([(POOL_ANCH, PLUS1), ('if len(P) and D["tp"][P].max() > D["d"][a]:', "if False:")], (a_indep, a_pit)),
    "BRw-m03_storozh_snyat": ([('if len(P) and D["tp"][P].max() > D["d"][a]:', "if False:")], (a_guard,)),
    "BRw-m04_normirovka_po_vsej_vyborke": ([("XT, XR = M.std(z[T], z[R[okR]])", "mu, sd = np.nanmean(z[~mask]), np.nanstd(z[~mask], ddof=1)\n    XT = np.column_stack([np.ones(len(T)), np.clip((z[T] - mu) / sd, -4, 4)])\n    XR = np.column_stack([np.ones(int(okR.sum())), np.clip((z[R[okR]] - mu) / sd, -4, 4)])")], (a_indep, a_pit, a_copy)),
    "BRw-m05_kT_primenyon": ([(A_FIN, A_FIN + "\n            kT = float(np.log(np.mean(U[T] * np.exp(-hT))))\n            lnA[okR] += kT\n            m -= kT")], (a_forced_theta, a_level_gate_k, a_copy)),
    "BRw-m06_obrezka_bez_granic": ([(A_FIN, "m = float(np.log(np.mean(np.exp(hT))))\n            lnA[okR] = hR - m\n            nclip = 0")], (a_indep, a_copy)),
    "BRw-m07_tsentr_h_vmesto_lme": ([(A_FIN, "m = float(hT.mean())\n            lnA[okR] = np.clip(hR - m, float(hT.min() - m), float(hT.max() - m))\n            nclip = 0")], (a_indep, a_level)),
    "BRw-m08_nejtral_ne_W9": ([("F = np.where(done, F0 * np.exp(lnA), F0)", 'F = np.where(done, F0 * np.exp(lnA), D["FR"][:n])')], (a_nest,)),
    "BRw-m09_LAM_L_nol": ([("LAM_L, BETA, S0, NP = 0.25,", "LAM_L, BETA, S0, NP = 0.0,")], (a_consts, a_indep, a_copy)),
    "BRw-m10_klyuch_wbr1_p": ([('"wbr1": dict(id="W15-BR1", x="b")', '"wbr1": dict(id="W15-BR1", x="p")')], (a_consts, a_keys, a_indep)),
    "BRw-m11_maska_v_T": ([("T = P[~mask[P]]", "T = P")], (a_mask, a_indep)),
    "BRw-m12_np_roll_x": ([('z, mask = D["Z"][spec(var)["x"]], D["mask"]', 'z, mask = np.roll(D["Z"][spec(var)["x"]], 1, axis=0), D["mask"]')], (a_indep, a_pit)),
    "BRw-m13_U_ot_SRCK": ([('U = D["rv"] / D["F0"]', 'U = D["rv"] / D["FR"]')], (a_indep, a_pair_sens)),
    "BRw-m14_MIN_POOL_100": ([("active=len(P) >= RW.MIN_POOL", "active=len(P) >= 100")], (a_boundary, a_indep)),
    "BRw-m15_th_of_ignoriruetsya": ([("th = fit(XT, U[T]) if th_of is None else np.asarray(th_of(XT, U[T], a), float)", "th = fit(XT, U[T])")], (a_nest,)),
    "BRw-m16_net_obucheniya": ([("th = fit(XT, U[T]) if th_of is None", "th = np.zeros(2) if th_of is None")], (a_improves, a_indep)),
    "BRw-m17_sha_sklada_ne_sveryaetsya": ([("if check and WBD.store_sha(st) != STORE_SHA:", "if False:")], (a_frame_store_sha,)),
    "BRw-m18_oracul_bez_normirovki": ([("return np.where(ok, g - (c + float(np.log(np.mean(np.exp(g[ok] - c))))), 0.0)", "return np.where(ok, g, 0.0)")], (a_oracle,)),
    "BRw-m19_shum_ne_zavisit_ot_seed": ([('xi = np.random.default_rng(seed).standard_normal(len(D["F0"]))', 'xi = np.random.default_rng(0).standard_normal(len(D["F0"]))')], (a_oracle,)),
    "BRw-m20_lambda_x2": ([("QM.fit_point(XT, UT, np.array([0.0, LAM_L]))", "QM.fit_point(XT, UT, np.array([0.0, 2 * LAM_L]))")], (a_indep, a_copy)),
    "BRw-m21_maska_po_lyubomu_ryadu_snyata": ([("mask = ~np.isfinite(np.column_stack([Z[k] for k in KEYS])).all(1)", "mask = ~np.isfinite(np.column_stack([Z[k] for k in KEYS])).any(1)")], (a_frame_mask,)),
    "BRw-m22_x_bez_standartizatsii_T": ([("XT, XR = M.std(z[T], z[R[okR]])", "XT, XR = M.std(z[T], z[R[okR]])\n    XT = XT.copy()\n    XT[:, 1] = XT[:, 1] * 0.5")], (a_indep, a_copy)),
    "BRw-m23_lev_ne_iz_primenyonnogo_slepye_vorota": ([(A_FIN, "hc = hT.mean()\n            lnA[okR], m, nclip = np.clip(hR - hc, (hT - hc).min(), (hT - hc).max()), hc, 0")], (a_indep, a_copy)),
    "BRw-m25_D1_lev_ne_iz_primenyonnogo_vorota_slepy": ([(A_FIN, "hc = hT.mean()\n            lnA[okR], m, nclip = np.clip(hR - hc, (hT - hc).min(), (hT - hc).max()), hc, 0"),
                                                         ("dA_T=float(np.mean(np.exp(lnT)) - 1.0)", "dA_T=float(np.mean(np.exp(hT - SM.lme(hT))) - 1.0)")], (a_indep, a_copy)),
    "BRw-m24_pul_s_dnyom_D": ([(POOL_ANCH, 'pool = pool or (lambda a: np.append(RL.pool_of("CK", None, x, a), a))'), ('if len(P) and D["tp"][P].max() > D["d"][a]:', "if False:")], (a_pit, a_pair_sens, a_indep)),
}
HON =[a_indep, a_copy, a_forced_theta, a_level, a_nest, a_guard, a_boundary, a_mask, a_frame_mask, a_keys, a_assemble, a_improves, a_null, a_pit, a_pair_sens, a_consts, a_frame_store_sha, a_oracle]


@pytest.mark.parametrize("c", HON, ids=lambda f: f.__name__)
def test_honest_walk(c):
    c(BW)


@pytest.mark.parametrize("k", list(MON), ids=list(MON))
def test_walk_mutant_caught(tmp_path, k):
    pairs, checks = MON[k]
    W = H.mutant(tmp_path, "wbr_walk", pairs)
    hit = []
    for c in checks:
        try:
            c(W)
        except CAUGHT as e:
            hit.append("%s: %s" % (c.__name__, str(e)[:60]))
    print("ПОЙМАН %d из %d: %s" % (len(hit), len(checks), hit))
    assert hit, "мутант %s не пойман" % k


def test_level_gate_d1_mutants_caught(tmp_path):
    """D1 (№ 205): ворота `_prop_bad` рабочего пути видят подмену строки применения (а) и «k_T применён» (θ задан) — ловится самими воротами, не только независимым решением."""
    a = H.mutant(tmp_path, "wbr_walk", [(A_FIN, "hc = hT.mean()\n            lnA[okR], m, nclip = np.clip(hR - hc, (hT - hc).min(), (hT - hc).max()), hc, 0")], "a")
    a_level_gate_a(a)
    k = H.mutant(tmp_path, "wbr_walk", [(A_FIN, A_FIN + "\n            kT = float(np.log(np.mean(U[T] * np.exp(-hT))))\n            lnA[okR] += kT\n            m -= kT")], "k")
    a_level_gate_k(k)
    with pytest.raises(AssertionError):
        a_level_gate_a(BW)      # честный путь: ворота пусты
    with pytest.raises(AssertionError):
        a_level_gate_k(BW)


def test_d1_blind_gate_is_documented_and_caught_by_independent_solution(tmp_path):
    """Мутант m25: применённый множитель неверен (а), а показатель dA_T считается не из него (класс D1) — ворота `_prop_bad` слепы (это и есть D1), независимое решение месяца и сверка с DR — ловят."""
    pairs = MON["BRw-m25_D1_lev_ne_iz_primenyonnogo_vorota_slepy"][0]
    W = H.mutant(tmp_path, "wbr_walk", pairs)
    Ds = eff_world()
    assert W.SW._prop_bad(Ds, W.walk(Ds, "wbr1")) == [], "стенд: ворота должны быть слепы к мутанту m25"
    with pytest.raises(AssertionError):
        a_indep(W)
    with pytest.raises(AssertionError):
        a_copy(W)


def test_cli_honest_and_mutant(tmp_path):
    a_cli(BW, tmp_path)
    W = H.mutant(tmp_path, "wbr_walk", [('if __name__ == "__main__":', "if False:")])
    with pytest.raises(AssertionError):
        a_cli(W, tmp_path)


def test_cli_check_prints_ok_mutant_silent(tmp_path):
    """№ 187: `-m … --check` печатает «OK»; мутант без `__main__` молчит с rc 0 (стенд). Честный `--check` — медленный (WBR_SLOW=1): читает склад и считает 75 месяцев × 3 ряда × 2 мира."""
    import os
    W = H.mutant(tmp_path, "wbr_walk", [('if __name__ == "__main__":', "if False:")])
    r = subprocess.run([sys.executable, "-W", "ignore", str(W.__file_copy__), "--check"], capture_output=True, text=True, cwd=H.ROOT, env=dict(os.environ, PYTHONPATH=str(H.ROOT)), timeout=300)
    assert r.returncode == 0 and "OK" not in r.stdout, "стенд: мутант без __main__ должен молча выходить"
    if os.environ.get("WBR_SLOW"):
        r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.wbr_walk", "--check"], capture_output=True, text=True, cwd=H.ROOT, env=dict(os.environ, PYTHONPATH=str(H.ROOT)), timeout=3000)
        assert r.returncode == 0 and r.stdout.strip().endswith("OK"), "честный --check не печатает OK: rc %d" % r.returncode
