"""W15-TW, тестировщик: проход `wtw_walk` (два окна, одна поправка) на синтетическом складе (seed 85900; реальные d, t⁺, W9, S-RCK только читаются, RV заменена) и мутанты (копии в tmp_path).
Независимо: свой пул (t⁺ ≤ D, по возрастанию t⁺), своё окно (ровно 250 последних), своя цель (BFGS + Ньютон), своя формула ln A; длинное окно сверяется с `wdr_walk.walk(D, "wdrr")` побитно.
Seeds: 85901 PIT; 85902 нуль; 85903 мир сдвига; 85904 выброс. Допуск 95900…95999 не вызывается."""
from __future__ import annotations

import types

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

import s18_wtw_helpers as H
from models_v2.s16 import x1_ya_walk as YA
from models_v2.s18 import wdr_walk as DW
from models_v2.s18 import wk_syn as KS
from models_v2.s18 import wtw_walk as BW

guard = H.guard
CAUGHT = H.CAUGHT
_C: dict = {}
LIT = dict(K=250, lam=0.25, minpool=630)      # литералы карточки (CARD разд. 4, 5, 7), не константы кода под тестом


def D0():
    return H.world(BW)


def eff_world(seed=85903, kind="shift"):
    k = ("e", seed, kind)
    if k not in _C:
        _C[k] = KS.with_rv(D0(), BW.eff(D0(), seed, kind))
    return _C[k]


def outlier_world():
    if "o" not in _C:
        Ds = H.copy_world(eff_world(85904))
        i = YA.month_starts(Ds["d"])[60] + 4
        Ds["Z"]["dr"][i] = 1e3
        _C["o"] = Ds
    return _C["o"]


def lme(h):
    c = float(np.max(h))
    return c + float(np.log(np.mean(np.exp(h - c))))


def my_pool(Ds, a):
    P = np.flatnonzero(Ds["tp"] <= Ds["d"][a])
    return P[np.argsort(Ds["tp"][P], kind="stable")]


def my_month(Ds, win, a, b):
    P = my_pool(Ds, a)
    if len(P) < LIT["minpool"]:
        return dict(n=len(P), active=False)
    Pw = P[-LIT["K"]:] if win == "s" else P
    z = Ds["Z"]["dr"][:, 0]
    mk = Ds["mask"]      # сама маска проверяется в test_s18_wtw_run (a_frame)
    T, R = Pw[~mk[Pw]], np.arange(a, b)
    R = R[~mk[R]]
    mu, sd = z[T].mean(), z[T].std(ddof=1)
    zt, zr = np.clip((z[T] - mu) / sd, -4, 4), np.clip((z[R] - mu) / sd, -4, 4)
    U = Ds["rv"][T] / Ds["F0"][T]
    f = lambda t: float(np.mean(U * np.exp(-(t[0] + t[1] * zt)) + t[0] + t[1] * zt) + LIT["lam"] * t[1] ** 2)  # noqa: E731
    t = minimize(f, np.zeros(2), method="BFGS", options=dict(gtol=1e-11)).x
    for _ in range(4):
        q = U * np.exp(-(t[0] + t[1] * zt))
        g = np.array([1 - q.mean(), np.mean(zt * (1 - q)) + 2 * LIT["lam"] * t[1]])
        Hs = np.array([[q.mean(), np.mean(zt * q)], [np.mean(zt * q), np.mean(zt * zt * q) + 2 * LIT["lam"]]])
        t = t - np.linalg.solve(Hs, g)
    h = t[1] * zt
    return dict(n=len(P), active=True, T=T, R=R, th=t, nw=len(Pw), lnA=np.clip(t[1] * zr, h.min(), h.max()) - lme(h))


def a_indep(W):
    for Ds in (eff_world(), outlier_world()):
        for win in ("s", "l"):
            for a, b, res in W.walk(Ds, win):
                m = my_month(Ds, win, a, b)
                assert res["n"] == m["n"] and bool(res["active"]) == m["active"], "пул / активность окна %s, месяц %s" % (win, Ds["d"][a])
                if not m["active"]:
                    continue
                assert res["nw"] == m["nw"] and np.array_equal(res["T"], m["T"]), "обучающий набор окна %s, месяц %s" % (win, Ds["d"][a])
                assert abs(res["p"][1] - m["th"][1]) < 1e-6, "наклон окна %s, месяц %s: %.8f ≠ %.8f" % (win, Ds["d"][a], res["p"][1], m["th"][1])
                assert np.max(np.abs(res["lnA"][m["R"] - a] - m["lnA"])) < 1e-6, "ln A окна %s, месяц %s" % (win, Ds["d"][a])


def a_window250(W):
    Ds = eff_world()
    ps, pl = W.both(Ds)
    n_act = 0
    for (a, _, rs), (_, _, rl) in zip(ps, pl):
        if not rs["active"]:
            continue
        n_act += 1
        P = my_pool(Ds, a)
        want = P[-250:]
        assert rs["nw"] == 250 and np.array_equal(rs["T"], want[~Ds["mask"][want]]), "короткое окно ≠ 250 последних закрытых пар (№ 156), месяц %s" % Ds["d"][a]
        assert rl["nw"] == rl["n"] == len(P) and np.array_equal(rl["T"], P[~Ds["mask"][P]]), "длинное окно ≠ всему пулу, месяц %s" % Ds["d"][a]
        assert Ds["tp"][rs["T"]].max() <= Ds["d"][a], "в окне пара t⁺ > D"
    assert n_act == 75, "активных месяцев %d ≠ 75" % n_act
    k_big = W.both(Ds, k_s=10 ** 9)[0]
    assert all(r["nw"] == r["n"] for _, _, r in k_big if r["active"]), "подмена k_s не действует"


def a_pool_guard(W):
    Ds = eff_world()
    for win in ("s", "l"):
        H.expect_refuse(lambda: W.walk(Ds, win, pool=lambda a: np.append(my_pool(Ds, a), a)), "окно %s: пул с парой t⁺ > D («закрыто + 1», № 102)" % win)
    H.expect_refuse(lambda: W.walk(Ds, "x"), "неизвестное окно")


def edge_months(Ds):
    ps = BW.walk(Ds, "s")
    out = []
    for a, b, r in ps:
        if r["active"] and b - a > 6:
            P = my_pool(Ds, a)
            if not Ds["mask"][[P[-1], P[-250], P[-251], a]].any():
                out.append((a, b, P))
    return [out[i] for i in (3, 25, 50)]


def a_pit(W):
    Ds = eff_world(85901)
    base = W.outputs(Ds, *W.both(Ds))
    rng = np.random.default_rng(85901)
    for a, b, P in edge_months(Ds):
        i, ds = a + 3, Ds["d"][a + 3]
        C = H.copy_world(Ds)
        ft, fd = Ds["tp"] > ds, Ds["d"] > ds
        C["rv"][ft] *= np.exp(rng.normal(0, 1.5, ft.sum()))
        C["F0"][fd] *= np.exp(rng.normal(0, 1.0, fd.sum()))
        C["FR"][fd] *= np.exp(rng.normal(0, 1.0, fd.sum()))
        C["Z"]["dr"][fd] += rng.normal(0, 2.0, (fd.sum(), 1))
        o = W.outputs(C, *W.both(C))
        assert all(o[s][: i + 1].tobytes() == base[s][: i + 1].tobytes() for s in ("TW1", "TWs", "long")), "порча будущего меняет прогноз ≤ d*, месяц %s" % Ds["d"][a]
        ch = {}
        for nm, j in (("последняя пара", P[-1]), ("старшая пара окна", P[-250]), ("пара перед окном", P[-251]), ("пара дня D (t⁺ > D)", a)):
            C = H.copy_world(Ds)
            C["rv"][j] *= 50.0
            o = W.outputs(C, *W.both(C))
            ch[nm] = tuple(o[s][a:b].tobytes() != base[s][a:b].tobytes() for s in ("TWs", "long", "TW1"))
        assert ch["последняя пара"] == (True, True, True), "порча последней пары пула не меняет выпуск: %s" % (ch,)
        assert ch["старшая пара окна"] == (True, True, True), "граница окна: старшая пара (№ 156): %s" % (ch,)
        assert ch["пара перед окном"] == (False, True, True), "граница окна: пара перед окном влияет на короткое (251?) или не на длинное: %s" % (ch,)
        assert ch["пара дня D (t⁺ > D)"] == (False, False, False), "пара с t⁺ > D влияет на выпуск месяца (№ 102): %s" % (ch,)


def a_long_eq_dr(W):
    Ds = eff_world()
    Dw = KS.with_rv(DW.frame(H.syn_store(), check=False), Ds["rv"])
    ps, pl = W.both(Ds)
    dw = DW.walk(Dw, "wdrr")
    assert len(pl) == len(dw)
    for (a, b, r), (a2, b2, q) in zip(pl, dw):
        assert (a, b) == (a2, b2) and r["active"] == q["active"] and r["n"] == q["n"], "месяцы / пул"
        if r["active"]:
            assert r["p"].tobytes() == q["p"].tobytes() and r["lnA"].tobytes() == q["lnA"].tobytes() and r["sha"] == q["sha"] and r["nT"] == q["nT"], "длинное окно ≠ DRr побитно, месяц %s" % Ds["d"][a]
    assert W.one(Ds, pl)["F"].to_numpy().tobytes() == DW.assemble(Dw, "wdrr", dw)["F"].to_numpy().tobytes(), "ряд длинного окна ≠ ряду DRr побитно"


def a_active(W):
    Ds = eff_world()
    ps, pl = W.both(Ds)
    pos = YA.month_starts(Ds["d"])
    want = [len(my_pool(Ds, a)) >= 630 for a in pos]
    assert [r["active"] for _, _, r in ps] == want == [r["active"] for _, _, r in pl], "включение окон: одно для обоих, по длине всего пула ≥ 630"
    first = next(pd.Timestamp(Ds["d"][a]) for a, _, r in ps if r["active"])
    assert first == pd.Timestamp("2020-08-03") and sum(want) == 75, "первое включение %s, месяцев %d" % (first, sum(want))
    o = W.outputs(Ds, ps, pl)
    off = np.zeros(len(Ds["d"]), bool)
    for a, b, r in ps:
        off[a:b] = not r["active"]
    assert (o["TW1"][off].tobytes() == Ds["F0"][off].tobytes() and o["TWs"][off].tobytes() == Ds["F0"][off].tobytes()), "до включения F ≠ W9 копией"
    assert o["act"].tolist() == (~off & ~Ds["mask"]).tolist(), "act = активные строки вне маски"


def a_outputs(W):
    Ds = eff_world()
    ps, pl = W.both(Ds)
    o = W.outputs(Ds, ps, pl)
    assert o["TW1"].tobytes() == (0.5 * o["TWs"] + 0.5 * o["long"]).tobytes(), "TW1 ≠ ½·F_s + ½·F_l (арифметическая смесь, веса ½·½)"
    assert np.max(np.abs(np.log(o["TWs"] / o["long"]))) > 1e-3, "стенд: окна не различаются"
    for win, key in (("s", "TWs"), ("l", "long")):
        F = Ds["F0"].copy()
        for a, b, _ in W.walk(Ds, win):
            m = my_month(Ds, win, a, b)
            if m["active"]:
                F[m["R"]] = Ds["F0"][m["R"]] * np.exp(m["lnA"])
        assert np.max(np.abs(np.log(F / o[key]))) < 1e-6, "ряд %s ≠ независимой сборке W9·exp(ln A)" % key
    t1, ts = W.assemble(Ds, "tw1", ps, pl), W.assemble(Ds, "tws", ps, pl)
    assert t1["F"].to_numpy().tobytes() == o["TW1"].tobytes() and ts["F"].to_numpy().tobytes() == o["TWs"].tobytes(), "assemble: ряд ≠ outputs"
    assert t1["F_s"].to_numpy().tobytes() == o["TWs"].tobytes() and t1["F_l"].to_numpy().tobytes() == o["long"].tobytes(), "assemble tw1: F_s / F_l"
    assert np.allclose(t1["lnA"], np.log(t1["F"] / t1["W9"]), rtol=0, atol=1e-15), "lnA итога ≠ ln(F/W9)"
    H.expect_refuse(lambda: W.assemble(Ds, "tw2", ps, pl), "неизвестный вариант")


def a_nest(W):
    Ds = eff_world()
    for c in (0.0, 0.37, -1.2):
        o = W.outputs(Ds, *W.both(Ds, th_of=lambda X, e, a, c=c: np.array([c, 0.0])))
        assert all(o[s].tobytes() == Ds["F0"].tobytes() for s in ("TW1", "TWs", "long")), "b̂₁ = 0 (b̂₀ = %.2f) — F ≠ W9 побитно" % c
    o = W.outputs(Ds, *W.both(Ds, k_s=10 ** 9))
    assert o["TW1"].tobytes() == o["long"].tobytes() == o["TWs"].tobytes(), "короткое окно ≥ |P| — TW1 = TWs = длинное побитно"
    o = W.outputs(Ds, *W.both(Ds))
    assert np.max(np.abs(np.log(o["TW1"] / Ds["F0"]))) > 1e-3, "стенд: поправка слепа"


def a_level(W, mp=None):
    Ds = eff_world()
    ps, pl = W.both(Ds)
    assert W._gates(Ds, ps, pl) == [], "честный проход: свойство уровня нарушено"
    for parts in (ps, pl):
        for a, b, r in parts:
            if r["active"]:
                assert r["lev"]["nclip_T"] == 0 and abs(r["lev"]["dA_T"]) <= 1e-12, "mean_T A ≠ 1"
                okR = ~Ds["mask"][np.arange(a, b)]
                assert abs(r["lev"]["mlnA_R"] - float(np.mean(r["lnA"][okR]))) < 1e-14 and abs(r["lev"]["mA_R"] - float(np.mean(np.exp(r["lnA"][okR])))) < 1e-14, "показатели R ≠ lnA прохода"
    real = W.SM.final
    fake = types.SimpleNamespace(final=lambda hT, hR: (lambda r: (r[0] + 0.05, r[1], r[2]))(real(hT, hR)), lme=W.SM.lme)
    mp.setattr(W, "SM", fake)      # применённый множитель сдвинут на ln A + 0,05: показатели уровня обязаны это показать (№ 205, D1)
    ps2, pl2 = W.both(Ds)
    bad = W._gates(Ds, ps2, pl2)
    assert bad and any("окно s" in x for x in bad) and any("окно l" in x for x in bad), "показатели уровня не видят сдвиг применённого множителя (D1, № 205)"
    assert all(abs(r["lev"]["dA_T"] - (np.exp(0.05) - 1)) < 1e-9 for _, _, r in ps2 if r["active"]), "dA_T ≠ e^0,05 − 1 при сдвиге множителя"


def _mix_oracle(Ds, rs, rl):
    z = Ds["Z"]["dr"][:, 0]

    def la(Tfit, Tapp, th):
        zt, za = (np.clip((z[Tfit] - z[Tfit].mean()) / z[Tfit].std(ddof=1), -4, 4), np.clip((z[Tapp] - z[Tfit].mean()) / z[Tfit].std(ddof=1), -4, 4))
        h = th * zt
        return np.exp(np.clip(th * za, h.min(), h.max()) - lme(h))
    Ts, Tl = rs["T"], rl["T"]
    ps_, pl_ = rs["p"][1], rl["p"][1]
    return (float(np.mean(0.5 * la(Ts, Tl, ps_) + 0.5 * la(Tl, Tl, pl_))) - 1.0, float(np.mean(0.5 * la(Ts, Ts, ps_) + 0.5 * la(Tl, Ts, pl_))) - 1.0)


def a_mix(W):
    Ds = eff_world()
    ps, pl = W.both(Ds)
    ml = W.mix_levels(Ds, ps, pl)
    act = [(rs, rl) for (_, _, rs), (_, _, rl) in zip(ps, pl) if rs["active"]]
    assert len(ml) == len(act) == 75
    for (rs, rl), row in zip(act, ml.itertuples()):
        a, b = _mix_oracle(Ds, rs, rl)
        assert abs(row.dmix_Tl - a) < 1e-12 and abs(row.dmix_Ts - b) < 1e-12, "диагностика итога ≠ независимой: %s" % row.refit
        assert row.p1_s == rs["p"][1] and row.p1_l == rl["p"][1]
    assert ml["dmix_Tl"].abs().max() > 1e-6 or ml["dmix_Ts"].abs().max() > 1e-6, "стенд: итог ограничения уровня не имеет — диагностика не нулевая"


def a_future_rows(W):
    Ds = eff_world(85902, "stat")
    ps, pl = W.both(Ds)
    assert all(r["T"] is None or Ds["tp"][r["T"]].max() <= Ds["d"][a] for a, _, r in ps + pl), "T содержит пару t⁺ > D"


HONEST = [a_indep, a_window250, a_pool_guard, a_pit, a_long_eq_dr, a_active, a_outputs, a_nest, a_mix, a_future_rows]
S = 'LAM_L, BETA, S0, NP, K_SHORT = 0.25, 0.10, KS.S0, 2, 250'
POOL = 'pool = pool or (lambda a: RL.pool_of("CK", None, x, a))'
GUARD = '        if len(P) and D["tp"][P].max() > D["d"][a]:'
ACT = "active=len(P) >= RW.MIN_POOL"
MUT = {
    "W-m01_K249": ([(S, S.replace("250", "249"))], a_window250),
    "W-m02_K251": ([(S, S.replace("250", "251"))], a_window250),
    "W-m03_P_minus_K_plus_1": ([("P[len(P) - min(kw, len(P)):]", "P[len(P) - min(kw, len(P)) + 1:]")], a_window250),
    "W-m04_pervye_250": ([("P[len(P) - min(kw, len(P)):]", "P[:min(kw, len(P))]")], a_window250),
    "W-m05_storozh_pary_snyat": ([(GUARD, "        if False:")], a_pool_guard),
    "W-m06_zakryto_plus_1_bez_storozha": ([(GUARD, "        if False:"), (POOL, 'pool = pool or (lambda a: np.append(RL.pool_of("CK", None, x, a), a))')], a_indep),
    "W-m06b_zakryto_plus_1_pit": ([(GUARD, "        if False:"), (POOL, 'pool = pool or (lambda a: np.append(RL.pool_of("CK", None, x, a), a))')], a_pit),
    "W-m07_lam_030": ([(S, S.replace("0.25", "0.30"))], a_long_eq_dr),
    "W-m07b_lam_030_indep": ([(S, S.replace("0.25", "0.30"))], a_indep),
    "W-m08_dlinnoe_2000": ([('"l": None}', '"l": 2000}')], a_long_eq_dr),
    "W-m09_T_s_maskoj": ([("    T = P[~mask[P]]", "    T = P")], a_indep),
    "W-m10_U_po_FR": ([('U = D["rv"] / D["F0"]', 'U = D["rv"] / D["FR"]')], a_indep),
    "W-m11_F0_iz_FR": ([('    F0 = D["F0"][:n]\n    F = np.where', '    F0 = D["FR"][:n]\n    F = np.where')], a_outputs),
    "W-m12_vesa_06_04": ([("TW1=0.5 * Fs + 0.5 * Fl", "TW1=0.6 * Fs + 0.4 * Fl")], a_outputs),
    "W-m13_geometricheskaya_smes": ([("TW1=0.5 * Fs + 0.5 * Fl", "TW1=np.exp(0.5 * np.log(Fs) + 0.5 * np.log(Fl))")], a_outputs),
    "W-m14_TWs_ravno_dlinnomu": ([("TWs=Fs, long=Fl", "TWs=Fl, long=Fl")], a_outputs),
    "W-m15_assemble_tw1_ryad_TWs": ([('df["F"], df["W9"] = o["TW1"], s["W9"]', 'df["F"], df["W9"] = o["TWs"], s["W9"]')], a_outputs),
    "W-m16_vklyuchenie_po_dline_okna": ([(ACT, "active=len(Pw) >= RW.MIN_POOL")], a_active),
    "W-m17_korotkoe_vklyuchaetsya_ranshe": ([(ACT, "active=(len(P) >= RW.MIN_POOL) if kw is None else (len(P) >= 250)")], a_active),
    "W-m18_k_s_ignoriruetsya": ([('return walk(D, "s", pool, th_of, k_s), walk', 'return walk(D, "s", pool, th_of), walk')], a_nest),
    "W-m19_th_of_ignoriruetsya": ([("th = fit(XT, U[T]) if th_of is None else np.asarray(th_of(XT, U[T], a), float)", "th = fit(XT, U[T])")], a_nest),
    "W-m20_mlnA_R_ne_iz_lnA": ([("mlnA_R=float(np.mean(lnA[okR]))", "mlnA_R=float(np.mean(lnT))")], a_level),
    "W-m21_vesa_mix_07_03": ([("dmix_Tl=float(np.mean(0.5 * As_l + 0.5 * Al_l))", "dmix_Tl=float(np.mean(0.7 * As_l + 0.3 * Al_l))")], a_mix),
    "W-m26_normirovka_po_vsej_vyborke": ([("    XT, XR = M.std(z[T], z[R[okR]])\n", "    mu, sd = z[~mask].mean(), z[~mask].std(ddof=1)\n    XT = np.column_stack([np.ones(len(T)), np.clip((z[T] - mu) / sd, -4, 4)])\n    XR = np.column_stack([np.ones(len(R[okR])), np.clip((z[R[okR]] - mu) / sd, -4, 4)])\n")], a_pit),
    "W-m26b_normirovka_po_vsej_vyborke_indep": ([("    XT, XR = M.std(z[T], z[R[okR]])\n", "    mu, sd = z[~mask].mean(), z[~mask].std(ddof=1)\n    XT = np.column_stack([np.ones(len(T)), np.clip((z[T] - mu) / sd, -4, 4)])\n    XR = np.column_stack([np.ones(len(R[okR])), np.clip((z[R[okR]] - mu) / sd, -4, 4)])\n")], a_indep),
    "W-m27_np_roll_priznaka": ([('    z, mask = D["Z"]["dr"], D["mask"]', '    z, mask = np.roll(D["Z"]["dr"], 1, axis=0), D["mask"]')], a_indep),
    "W-m28_neytralnaya_tochka_ne_W9": ([("F = np.where(done, F0 * np.exp(lnA), F0)", "F = np.where(done, F0 * np.exp(lnA + 1e-9), F0)")], a_nest),
    "W-m22_mix_Ts_vesa": ([("dmix_Ts=float(np.mean(0.5 * As_s + 0.5 * Al_s))", "dmix_Ts=float(np.mean(0.4 * As_s + 0.6 * Al_s))")], a_mix),
}
FIN = "lnA[okR], m, nclip = SM.final(hT, hR)"
LEV_MUT = {
    "W-m23_dA_T_ne_iz_primenyonnogo_mnozhitelya_205": [("dA_T=float(np.mean(np.exp(lnT)) - 1.0)", "dA_T=float(np.mean(np.exp(hT - m)) - 1.0)")],
    "W-m24_kT_primenyon": [(FIN, FIN + "\n            lnA[okR] = lnA[okR] + float(np.log(np.mean(U[T] * np.exp(-hT))))")],
    "W-m25_clip_h_minus_mean_T_h": [(FIN, "m = float(hT.mean())\n            lnA[okR] = np.clip(hR - m, float(hT.min()), float(hT.max()))\n            nclip = 0")],
}


@pytest.mark.parametrize("c", HONEST, ids=lambda f: f.__name__)
def test_honest_walk(c):
    c(BW)


def test_honest_level(monkeypatch):
    a_level(BW, monkeypatch)


def test_control_copy_clean(tmp_path, monkeypatch):
    W = H.mutant(tmp_path, "wtw_walk", [], "ctl")
    for c in HONEST:
        c(W)
    a_level(W, monkeypatch)


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_walk_mutant_caught(tmp_path, k):
    pairs, check = MUT[k]
    W = H.mutant(tmp_path, "wtw_walk", pairs)
    with pytest.raises(CAUGHT):
        check(W)


@pytest.mark.parametrize("k", list(LEV_MUT), ids=list(LEV_MUT))
def test_level_mutant_caught(tmp_path, monkeypatch, k):
    W = H.mutant(tmp_path, "wtw_walk", LEV_MUT[k])
    with pytest.raises(CAUGHT):
        a_level(W, monkeypatch)
