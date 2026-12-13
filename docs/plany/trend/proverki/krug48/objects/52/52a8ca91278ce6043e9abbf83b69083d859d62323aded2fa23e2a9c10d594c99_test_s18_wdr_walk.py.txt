"""W15-DR, тестировщик: проход `wdr_walk` на синтетическом складе (признаки — случайные, seed 85100; реальные d, t⁺, W9, S-RCK только читаются, RV заменена) и мутанты (копии в tmp_path).
Независимое решение месяца: свой пул (t⁺ ≤ D), z̃ по T, цель mean[U e^{−θ₀−θ₁z̃} + θ₀ + θ₁z̃] + 0,25 θ₁² (свой BFGS + Ньютон), ln A по формуле блока. Seeds: 85101 PIT, 85102 выброс, 85110…85114 нуль, 85120…85124 эффект."""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

import s18_wdr_helpers as H
from models_v2.s16 import x1_ya_walk as YA
from models_v2.s18 import wdr_walk as DW
from models_v2.s18 import wf_data as WFD
from models_v2.s18 import wk_syn as KS

guard = H.guard      # сторож боевых артефактов (№ 204 г): до == после
CAUGHT, VARS, KEY = H.CAUGHT, ("wdr1", "wdrr", "wdre"), {"wdr1": "u", "wdrr": "dr", "wdre": "er"}
_C: dict = {}


def D0():
    if "D" not in _C:
        _C["D"] = H.world(DW)
    return _C["D"]


def eff_world(seed=85120, key="u"):
    k = ("e", seed, key)
    if k not in _C:
        _C[k] = KS.with_rv(D0(), DW.eff(D0(), seed, key))
    return _C[k]


def outlier_world():
    if "o" not in _C:
        Ds = H.copy_world(eff_world(85102))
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
    mk = ~np.isfinite(np.column_stack([Ds["Z"][k][:, 0] for k in ("u", "dr", "er")])).all(1)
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


def a_forced_theta(W):
    """θ̂ задан снаружи (не оптимум): ln A_R = clip(θ₁z̃_R; min_T, max_T) − ln mean_T e^{θ₁z̃_T}. На оптимуме k_T ≈ 6e-13 (θ₀ его гасит) — мутант «k_T применён» там эквивалентен, поэтому проверка вне оптимума."""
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


def a_level(W):
    Ds = eff_world()
    for v in VARS:
        bad = W.SW._prop_bad(Ds, W.walk(Ds, v))
        assert not bad, "свойство mean_T A = 1: %s" % bad[:2]


def a_nest(W):
    for Ds in (D0(), eff_world()):
        for v in VARS:
            F = W.assemble(Ds, v, W.walk(Ds, v, pool=lambda a: np.array([], int)))["F"].to_numpy()
            assert F.tobytes() == Ds["F0"].tobytes(), "%s: пустой пул — F ≠ W9 побитно" % v
    Ds = eff_world()
    for v in VARS:
        for c in (0.0, 0.37, -1.2):
            F = W.assemble(Ds, v, W.walk(Ds, v, th_of=lambda X, e, a, c=c: np.array([c, 0.0])))["F"].to_numpy()
            assert F.tobytes() == Ds["F0"].tobytes(), "%s: b̂₁ = 0 (b̂₀ = %s) — F ≠ W9 побитно" % (v, c)


def a_guard(W):
    Ds = eff_world()
    plus1 = lambda a: np.append(np.flatnonzero(Ds["tp"] <= Ds["d"][a]), a)  # noqa: E731
    for v in VARS:
        H.expect_refuse(lambda: W.walk(Ds, v, pool=plus1), "%s: пул «закрыто + 1»" % v)


def a_boundary(W):
    Ds = eff_world()
    for n_pool, act in ((629, False), (630, True)):
        parts = W.walk(Ds, "wdr1", pool=lambda a, n=n_pool: np.flatnonzero(Ds["tp"] <= Ds["d"][a])[:n])
        last = [r for a, b, r in parts if r["n"] == n_pool]
        assert last and all(bool(r["active"]) == act for r in last), "граница включения: пул %d, active ожидается %s" % (n_pool, act)
        if not act:
            F = W.assemble(Ds, "wdr1", parts)["F"].to_numpy()
            assert F.tobytes() == Ds["F0"].tobytes(), "неактивные месяцы: F ≠ W9"


def a_mask(W):
    Ds = eff_world()
    for v in VARS:
        parts = W.walk(Ds, v)
        df = W.assemble(Ds, v, parts)
        mk = df["masked"].to_numpy()
        assert mk.sum() == Ds["mask"].sum() and mk[:40].all(), "маска"
        assert df["F"].to_numpy()[mk].tobytes() == Ds["F0"][mk].tobytes() and (df["lnA"].to_numpy()[mk] == 0).all(), "строки маски: F ≠ W9 копией"
        for a, b, r in parts:
            if r["active"]:
                P = np.flatnonzero(Ds["tp"] <= Ds["d"][a])
                assert r["nT"] == int((~Ds["mask"][P]).sum()), "маска не исключена из T"


def a_keys(W):
    Ds = eff_world()
    base = {v: W.assemble(Ds, v, W.walk(Ds, v))["F"].to_numpy().tobytes() for v in VARS}
    assert len(set(base.values())) == 3, "три ряда не различаются"
    for chg, same in (("er", ("wdr1", "wdrr")), ("dr", ("wdr1", "wdre")), ("u", ("wdrr", "wdre"))):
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


def a_improves(W):
    q0 = q1 = 0.0
    for sd in (85120, 85121, 85122):
        Ds = eff_world(sd)
        df = W.assemble(Ds, "wdr1", W.walk(Ds, "wdr1"))
        a = (df["active"] & ~df["masked"]).to_numpy()
        q0 += KS.qlike(Ds["rv"][a], Ds["F0"][a])
        q1 += KS.qlike(Ds["rv"][a], df["F"].to_numpy()[a])
    assert q1 < q0, "в мире эффекта процедура не лучше W9 (%.5f ≥ %.5f)" % (q1, q0)


def a_null(W):
    cost = []
    for sd in range(85110, 85115):
        Ds = KS.with_rv(D0(), KS.null(D0(), sd))
        df = W.assemble(Ds, "wdr1", W.walk(Ds, "wdr1"))
        a = (df["active"] & ~df["masked"]).to_numpy()
        cost.append(100 * (KS.qlike(Ds["rv"][a], df["F"].to_numpy()[a]) / KS.qlike(Ds["rv"][a], Ds["F0"][a]) - 1))
    assert np.mean(cost) <= 0.5, "B8 на нуле %.3f %% > 0,50" % np.mean(cost)


def a_pit(W):
    Ds, rng = eff_world(85101), np.random.default_rng(85101)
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
    Ds = eff_world(85101)
    pos = YA.month_starts(Ds["d"])
    a = [x for x in pos if (Ds["tp"] <= Ds["d"][x]).sum() >= 630][30]
    P = np.flatnonzero(Ds["tp"] <= Ds["d"][a])
    j = int(P[np.argmax(Ds["tp"][P])])
    b = [y for x, y in zip(pos, pos[1:] + [len(Ds["d"])]) if x == a][0]
    base = W.assemble(Ds, "wdr1", W.walk(Ds, "wdr1"))["F"].to_numpy()[a:b].tobytes()
    seen = {}
    for what, key in (("RV", "rv"), ("W9", "F0"), ("S-RCK", "FR")):
        C = H.copy_world(Ds)
        C[key][j] *= 50.0
        seen[what] = W.assemble(C, "wdr1", W.walk(C, "wdr1"))["F"].to_numpy()[a:b].tobytes() != base
    C = H.copy_world(Ds)
    C["Z"]["u"][j] += 3.0
    seen["x"] = W.assemble(C, "wdr1", W.walk(C, "wdr1"))["F"].to_numpy()[a:b].tobytes() != base
    assert seen == {"RV": True, "W9": True, "S-RCK": False, "x": True}, "чувствительность к паре пула: %s" % seen


def a_consts(W):
    assert (W.LAM_L, W.BETA, W.NP) == (0.25, 0.10, 2), "постоянные"
    assert {k: (v["id"], v["x"]) for k, v in W.VARS.items()} == {"wdr1": ("W15-DR1", "u"), "wdrr": ("W15-DRr", "dr"), "wdre": ("W15-DRe", "er")}, "VARS"


def a_frame_store_sha(W):
    H.expect_refuse(lambda: W.frame(H.syn_store(), check=True), "frame со складом другого sha")


def a_oracle(W):
    Ds = D0()
    for key in ("u", "dr", "er"):
        g = W.g_eff(Ds, key)
        ok = ~Ds["mask"]
        assert abs(np.mean(np.exp(g[ok])) - 1) < 1e-12 and (g[~ok] == 0).all(), "g_eff: mean e^g ≠ 1 или маска"
        assert np.array_equal(W.oracle(Ds, key), Ds["F0"] * np.exp(g)), "oracle ≠ W9·e^g"
    assert np.array_equal(W.eff(Ds, 85130, "u"), W.eff(Ds, 85130, "u")) and not np.array_equal(W.eff(Ds, 85130, "u"), W.eff(Ds, 85131, "u")), "eff: seed"


# ---- эффектные проверки: run / check (OUT, load, rck подменены)
def _noreg(mp, W):
    mp.setattr(W.REG, "require", lambda team, cfg, trials=None: None)


def a_run_registry(W, mp, tmp):
    mp.setattr(W, "OUT", tmp)
    mp.setattr(W.REG, "require", lambda team, cfg, trials=None: (_ for _ in ()).throw(SystemExit("нет в реестре")))
    mp.setattr(W, "load", lambda: (_ for _ in ()).throw(AssertionError("данные прочитаны до реестра")))
    H.expect_refuse(lambda: W.run("wdr1"), "run без регистрации")


def a_run_overwrite(W, mp, tmp):
    mp.setattr(W, "OUT", tmp)
    _noreg(mp, W)
    (tmp / "W15-DR1.parquet").write_bytes(b"x")
    mp.setattr(W, "load", lambda: (_ for _ in ()).throw(AssertionError("перезапись: данные прочитаны")))
    H.expect_refuse(lambda: W.run("wdr1"), "повторная запись")
    assert (tmp / "W15-DR1.parquet").read_bytes() == b"x", "файл изменён"


def _flow(W, mp, tmp, mode):
    Ds = eff_world()
    ref = pd.DataFrame({"d": Ds["d"], "t_plus": Ds["tp"], "rv": Ds["x"]["rv"].to_numpy() * (1.0 if mode != "ref" else 1.01)})
    rk = tmp / "rck.parquet"
    ref.to_parquet(rk)
    mp.setattr(WFD, "RCK", rk)
    mp.setattr(W, "OUT", tmp / "o")
    _noreg(mp, W)
    mp.setattr(W, "load", lambda: Ds)
    if mode == "nan":
        orig = W.assemble
        mp.setattr(W, "assemble", lambda *a, **k: orig(*a, **k).assign(F=lambda d: d["F"].where(d.index != 5, np.nan)))
    if mode == "prop":
        mp.setattr(W.SW, "_prop_bad", lambda D, p: ["подложено"])
    if mode == "ok":
        df = W.run("wdr1")
        f = tmp / "o" / "W15-DR1.parquet"
        assert f.exists() and len(pd.read_parquet(f)) == len(Ds["d"]) and np.isfinite(df["F"]).all(), "запись"
        assert sorted(p.name for p in (tmp / "o").iterdir() if p.is_file()) == ["W15-DR1.parquet"], "лишние файлы в верхнем каталоге выходов"
        H.expect_refuse(lambda: W.run("wdr1"), "повтор")
        return
    H.expect_refuse(lambda: W.run("wdr1"), "run при режиме " + mode)
    assert not (tmp / "o" / "W15-DR1.parquet").exists(), "запись до отказа (№ 174)"


def a_run_ok(W, mp, tmp):
    _flow(W, mp, tmp, "ok")


def a_run_ref(W, mp, tmp):
    _flow(W, mp, tmp, "ref")


def a_run_finite(W, mp, tmp):
    _flow(W, mp, tmp, "nan")


def a_run_prop(W, mp, tmp):
    _flow(W, mp, tmp, "prop")


def a_check_readonly(W, mp, tmp):
    mp.setattr(W, "OUT", tmp)
    mp.setattr(W, "syn_frame", lambda: D0())
    before = sorted(p.name for p in tmp.rglob("*"))
    bad = W.check()
    assert sorted(p.name for p in tmp.rglob("*")) == before, "--check записал файл"
    assert bad == [], "честный check не пуст: %s" % bad[:2]


def a_check_prop(W, mp, tmp):
    mp.setattr(W, "OUT", tmp)
    mp.setattr(W, "syn_frame", lambda: D0())
    mp.setattr(W.SW, "_prop_bad", lambda D, p: ["подложено"])
    assert W.check(), "check не видит нарушения свойства уровня"


def a_cli(W, tmp):
    f = getattr(W, "__file_copy__", None) or H.S18 / "wdr_walk.py"
    r = subprocess.run([sys.executable, "-W", "ignore", str(f), "--bogus"], capture_output=True, text=True, cwd=H.ROOT, env=dict(__import__("os").environ, PYTHONPATH=str(H.ROOT)), timeout=300)
    assert r.returncode == 2 and "W15-DR" in r.stdout, "CLI без __main__: rc %d" % r.returncode


MON = {
    "TW-m01_zakryto_plus1_po_umolchaniyu": ([("pool = pool or (lambda a: RL.pool_of(\"CK\", None, x, a))", "pool = pool or (lambda a: np.append(RL.pool_of(\"CK\", None, x, a), a))")], (a_indep, a_guard)),
    "TW-m02_zakryto_plus1_i_storozh_snyat": ([("pool = pool or (lambda a: RL.pool_of(\"CK\", None, x, a))", "pool = pool or (lambda a: np.append(RL.pool_of(\"CK\", None, x, a), a))"),
                                              ('if len(P) and D["tp"][P].max() > D["d"][a]:', "if False:")], (a_indep, a_pit)),
    "TW-m03_storozh_snyat": ([('if len(P) and D["tp"][P].max() > D["d"][a]:', "if False:")], (a_guard,)),
    "TW-m04_normirovka_po_vsej_vyborke": ([("XT, XR = M.std(z[T], z[R[okR]])", "mu, sd = np.nanmean(z[~mask]), np.nanstd(z[~mask], ddof=1)\n    XT = np.column_stack([np.ones(len(T)), np.clip((z[T] - mu) / sd, -4, 4)])\n    XR = np.column_stack([np.ones(int(okR.sum())), np.clip((z[R[okR]] - mu) / sd, -4, 4)])")], (a_indep, a_pit)),
    "TW-m05_kT_primenyon": ([("lnA[okR], m, nclip = SM.final(hT, hR)", "lnA[okR], m, nclip = SM.final(hT, hR)\n            kT = float(np.log(np.mean(U[T] * np.exp(-hT))))\n            lnA[okR] += kT\n            m -= kT")], (a_forced_theta,)),
    "TW-m06_obrezka_bez_granic": ([("lnA[okR], m, nclip = SM.final(hT, hR)", "m = float(np.log(np.mean(np.exp(hT))))\n            lnA[okR] = hR - m\n            nclip = 0")], (a_indep,)),
    "TW-m07_tsentr_h_vmesto_lme": ([("lnA[okR], m, nclip = SM.final(hT, hR)", "m = float(hT.mean())\n            lnA[okR] = np.clip(hR - m, float(hT.min() - m), float(hT.max() - m))\n            nclip = 0")], (a_indep, a_level)),
    "TW-m08_nejtral_ne_W9": ([("F = np.where(done, F0 * np.exp(lnA), F0)", 'F = np.where(done, F0 * np.exp(lnA), D["FR"][:n])')], (a_nest,)),
    "TW-m09_LAM_L_nol": ([("LAM_L, BETA, S0, NP = 0.25,", "LAM_L, BETA, S0, NP = 0.0,")], (a_consts, a_indep)),
    "TW-m10_klyuch_wdr1_dr": ([('"wdr1": dict(id="W15-DR1", x="u")', '"wdr1": dict(id="W15-DR1", x="dr")')], (a_consts, a_keys, a_indep)),
    "TW-m11_maska_v_T": ([("T = P[~mask[P]]", "T = P")], (a_mask, a_indep)),
    "TW-m12_np_roll_x": ([('z, mask = D["Z"][spec(var)["x"]], D["mask"]', 'z, mask = np.roll(D["Z"][spec(var)["x"]], 1, axis=0), D["mask"]')], (a_indep, a_pit)),
    "TW-m13_U_ot_SRCK": ([('U = D["rv"] / D["F0"]', 'U = D["rv"] / D["FR"]')], (a_indep, a_pair_sens)),
    "TW-m14_MIN_POOL_100": ([("active=len(P) >= RW.MIN_POOL", "active=len(P) >= 100")], (a_boundary, a_indep)),
    "TW-m15_th_of_ignoriruetsya": ([("th = fit(XT, U[T]) if th_of is None else np.asarray(th_of(XT, U[T], a), float)", "th = fit(XT, U[T])")], (a_nest,)),
    "TW-m16_net_obucheniya": ([("th = fit(XT, U[T]) if th_of is None", "th = np.zeros(2) if th_of is None")], (a_improves, a_indep)),
    "TW-m17_sha_sklada_ne_sveryaetsya": ([("if check and WDD.store_sha(st) != STORE_SHA:", "if False:")], (a_frame_store_sha,)),
    "TW-m18_oracul_bez_normirovki": ([("return np.where(ok, g - (c + float(np.log(np.mean(np.exp(g[ok] - c))))), 0.0)", "return np.where(ok, g, 0.0)")], (a_oracle,)),
    "TW-m19_novyj_signal_s_budushchim_xi": ([("xi = np.random.default_rng(seed).standard_normal(len(D[\"F0\"]))", "xi = np.random.default_rng(0).standard_normal(len(D[\"F0\"]))")], (a_oracle,)),
}
EFF = {
    "TW-m21_run_bez_reestra": ([('REG.require("DR", spec(var)["id"])', "pass")], a_run_registry),
    "TW-m22_run_perezapisyvaet": ([("if f.exists():", "if False:")], a_run_overwrite),
    "TW-m23_run_bez_sverki_rck": ([("if len(df) != WFD.N_D or not all(", "if False and not all(")], a_run_ref),
    "TW-m24_run_bez_konechnosti": ([('if not (np.isfinite(df["F"]).all() and (df["F"] > 0).all()):', "if False:")], a_run_finite),
    "TW-m25_run_bez_svojstva_urovnya": ([("    bad = SW._prop_bad(D, parts)\n    if bad:", "    bad = []\n    if bad:")], a_run_prop),
    "TW-m26_check_pishet_fajl": ([("    bad = []\n    saved = {v: OUT", '    OUT.mkdir(parents=True, exist_ok=True)\n    (OUT / "x.txt").write_text("1")\n    bad = []\n    saved = {v: OUT')], a_check_readonly),
    "TW-m27_check_bez_svojstva": ([('bad += ["[%s] %s %s" % (name, v, b) for b in SW._prop_bad(Ds, parts)]', "bad += []")], a_check_prop),
}


@pytest.mark.parametrize("c", [a_indep, a_forced_theta, a_level, a_nest, a_guard, a_boundary, a_mask, a_keys, a_assemble, a_improves, a_null, a_pit, a_pair_sens, a_consts, a_frame_store_sha, a_oracle], ids=lambda f: f.__name__)
def test_honest_walk(c):
    c(DW)


@pytest.mark.parametrize("c", [a_run_registry, a_run_overwrite, a_run_ok, a_run_ref, a_run_finite, a_run_prop, a_check_readonly, a_check_prop], ids=lambda f: f.__name__)
def test_honest_effect(tmp_path, monkeypatch, c):
    c(DW, monkeypatch, tmp_path)


@pytest.mark.parametrize("k", list(MON), ids=list(MON))
def test_walk_mutant_caught(tmp_path, k):
    pairs, checks = MON[k]
    W = H.mutant(tmp_path, "wdr_walk", pairs)
    hit = []
    for c in checks:
        try:
            c(W)
        except CAUGHT as e:
            hit.append("%s: %s" % (c.__name__, str(e)[:60]))
    print("ПОЙМАН %d из %d: %s" % (len(hit), len(checks), hit))
    assert hit, "мутант %s не пойман" % k


@pytest.mark.parametrize("k", list(EFF), ids=list(EFF))
def test_effect_mutant_caught(tmp_path, monkeypatch, k):
    pairs, check = EFF[k]
    W = H.mutant(tmp_path, "wdr_walk", pairs)
    with pytest.raises(CAUGHT):
        check(W, monkeypatch, tmp_path)


def test_cli_honest_and_mutant(tmp_path):
    a_cli(DW, tmp_path)
    W = H.mutant(tmp_path, "wdr_walk", [('if __name__ == "__main__":', "if False:")])
    with pytest.raises(AssertionError):
        a_cli(W, tmp_path)
