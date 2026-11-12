"""S-B10-IMPL-2 (Ж-260), тестировщик: детекторы PIT (W.G4), правила выбора, известных ответов выпуска, протокола SC, включения и вложений Н1–Н4, Н6 для `b10_walk`. Список замечаний: на честном коде пуст."""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import torch

from models_v2.s18 import b10_layers as BL
from models_v2.s18 import b10_model as BM
from models_v2.s18 import b10_walk as BW
from models_v2.s18 import b10_walk_m as BWM
from models_v2.s18 import cm_feat as CF
from models_v2.s18 import cm_model as CM
from models_v2.s18 import cm_walk_chk as CWC
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as W
from models_v2.s18.r_walk_ctx import Ctx
import test_s18_b10_walk_h as K

INF = K.INF
KEYS = ("lam", "w", "G", "c", "m", "theta", "b", "om", "spread", "val")
CASES_R = [({0.1: [1, 0, 0], 0.01: [0, 0, 0], 0.001: [0, 1, 0]}, 0.0), ({0.1: [1, 1, 0], 0.01: [1, 1, 1], 0.001: [1, 1, 1]}, 0.01), ({0.1: [0, 0, 0], 0.01: [0, 0, 0], 0.001: [0, 0, 0]}, 0.0),
           ({0.1: [1, 1, 1], 0.01: [0, 0, 0], 0.001: [0, 0, 0]}, 0.1), ({0.1: [0, 1, 1], 0.01: [1, 0, 1], 0.001: [1, 1, 0]}, 0.1), ({0.1: [1, 0, 0], 0.01: [1, 0, 0], 0.001: [1, 0, 0]}, 0.0)]


def world(rows=None, after=None, seed=2):
    x2 = K.cx().x.copy()
    if rows is not None:
        x2.loc[x2.index[np.asarray(rows)], "rv"] = np.random.default_rng(seed).uniform(1.0, 1e3, len(rows))
    feat = CF.load_feat() if after is None else CF.build(tab=CWC._spoil(CF.load_c(), after, seed))
    return Ctx("CK", CM.build_data(x2, feat), K.cx().lv, x2, K.cx().gap, K.cx().dp)


def same_res(r1, r2, keys=KEYS) -> bool:
    return all(K.eq(r1[k], r2[k]) for k in keys)


def pit_problems(var: str, k: int = 3) -> list:
    """W.G4: порча RV пар t⁺ > D и строк feat сессий > D; замена заполнителя префикса; порча RV V_b не меняет подгонки на T_b."""
    cx, bad, parts = K.cx(), [], K.walk_k(var, k)
    xd, tp = pd.DatetimeIndex(cx.x["d"]), pd.DatetimeIndex(cx.x["t_plus"])
    for a, b in K.active_ms(var)[k - 1:k]:
        C, Bd = K.prefix(var, parts, a)
        base = K.spy_month(var, a, b, C, Bd)
        mask = np.flatnonzero(np.asarray(tp > xd[a]))
        ra = K.spy_month(var, a, b, C, Bd, world(after=xd[a]))[0]
        rb = K.spy_month(var, a, b, C, Bd, world(mask, xd[b - 1], 3))[0]
        C2, B2, rng = C.copy(), Bd.copy(), np.random.default_rng(7)
        C2[a:], B2[a:] = rng.uniform(0.3, 3.0, len(C) - a), rng.normal(0, 1, (len(C) - a, 2))
        rc = K.spy_month(var, a, b, C2, B2)[0]
        bad += ["%s %d: порча feat сессий > D меняет месяц" % (var, a)] * (not same_res(base[0], ra)) + ["%s %d: порча RV t⁺ > D меняет месяц" % (var, a)] * (not same_res(base[0], rb, KEYS + ("C",)))
        bad += ["%s %d: заполнитель префикса влияет" % (var, a)] * (not same_res(base[0], rc, KEYS + ("C",)))
        P = K.pool_np(a)
        vb = P[-252:-126] if BW.VARS[var][1] == "R" else P[-126:]
        sp = K.spy_month(var, a, b, C, Bd, world(vb, xd[a], 4))
        key = lambda f: (int(f[0].sel[0]), int(f[0].sel[-1]), len(f[0].sel), f[2])
        got = {key(f): f[4][0] for f in sp[4]}
        for f in base[4]:
            if not set(np.asarray(f[0].sel).tolist()) & set(vb.tolist()):
                bad += ["%s %d: подгонка на множестве без V_b изменилась при порче RV V_b" % (var, a)] * (key(f) in got and not K.eq(got[key(f)], f[4][0]))
    return bad


def decide_problems(var: str) -> list:
    """Известный ответ: λ* и w по заданным G (6 случаев); G сохранён; λ* = 0 ⇒ (θ, b) ≡ 0, C = C⁰ копией."""
    (a, b), bad, c0 = K.active_ms(var)[0], [], BW.c0_of(var, K.cx())
    C, Bd = K.prefix(var, (), a)
    for i, (wins, want) in enumerate(CASES_R):
        calls = iter(range(9))
        def gain(VT, VV, kind, lam, base):
            j = next(calls)
            return -1.0 if wins[W.LAMS[j % 3]][j // 3] else 1.0
        with K.patched(BWM, _gain=gain):
            r = BW.fit_at(var, K.cx(), a, b, C, Bd)
        bad += ["случай %d: λ* %s вместо %s" % (i, r["lam"], want)] * (r["lam"] != want)
        bad += ["случай %d: G не сохранён" % i] * any(r["G"][li, j] != (-1.0 if wins[lam][j] else 1.0) for li, lam in enumerate(W.LAMS) for j in range(3))
        if want == 0.0:
            bad += ["случай %d: λ* = 0, но (θ, b) ≠ 0 или C ≠ C⁰" % i] * bool(r["theta"].any() or r["b"].any() or not K.eq(r["C"], c0[a:b]))
    return bad


def stub_v(kind: str, lam=None):
    b = {None: (0.4, -0.3), 1e-4: (0.2, 0.1), 1e-3: (-0.1, 0.3), 1e-2: (0.05, 0.0)}[lam]
    th = np.array([0.05, 0.1, 0.1, 0.05, 0.0, 0.0])
    return np.concatenate([th, b]) if kind == "joint" else np.array(b)


def gain_problems(var: str) -> list:
    """Известный ответ выпуска: подгонка подменена постоянным v; G[λ][j] = mean ℓ(RV, F(v)) − mean ℓ(RV, F(0)) на V_j (обычная QLIKE); выпущены v, C = C⁰·𝓜(θ)."""
    (a, b), bad = K.active_ms(var)[0], []
    kind = BW.VARS[var][0]
    v = stub_v(kind)
    fs = lambda V, k_, lam, mode: (v, 0.0, [], (1.0, 1.0), INF, 1.0)
    C, Bd = K.prefix(var, (), a)
    r, views, _, Vs, _ = K.spy_month(var, a, b, C, Bd, fit_set=fs)
    th, bb = BM.split(v, kind)
    for j in range(3):
        V = Vs[2 * j + 1]
        want = float(np.mean(K.ell_ref(V.rv.numpy(), K.lnf_ref(V, th, bb))) - np.mean(K.ell_ref(V.rv.numpy(), K.lnf_ref(V, None, np.zeros(2)))))
        bad += ["G[·][%d] = %s вместо %.12e" % (j, r["G"][:, j], want)] * bool(np.abs(r["G"][:, j] - want).max() > 1e-12)
    with K.patched(BWM, _gain=lambda *a: -1.0):     # выигрыш у всех λ в 3 блоках ⇒ λ* = 0,1; выпускается v
        r = K.spy_month(var, a, b, C, Bd, fit_set=fs)[0]
    bad += ["λ* ≠ 0,1 при выигрыше везде"] * (r["lam"] != 0.1) + ["b выпуска ≠ v"] * (not K.eq(r["b"], bb)) + ["θ выпуска ≠ v"] * (th is not None and not K.eq(r["theta"], th))
    if th is not None:
        c0 = BW.c0_of(var, K.cx())[a:b]
        want = c0 * CM.forward(torch.as_tensor(th), K.cx().D.view(np.arange(a, b)), "CK")["M"].numpy()
        bad += ["C выпуска ≠ C⁰·𝓜(θ)"] * (not np.allclose(r["C"], want, rtol=1e-12))
    return bad


def sc_problems() -> list:
    """b10f: |P| < 252 — λ = 1e-2 без валидации; иначе λ = argmin обычной QLIKE на последних 126, ничья — больший λ; независимый val; режим plain, c = ∞, m = 1."""
    bad, parts = [], K.walk_k("b10f", 8)
    act = K.active_ms("b10f")
    for a, b in act[:8]:
        r = next(p[2] for p in parts if p[0] == a)
        if len(K.pool_np(a)) < 252:
            bad += ["месяц %d: |P| < 252, λ = %s, val %s" % (a, r["lam"], r["val"])] * bool(r["lam"] != 1e-2 or not np.isnan(r["val"]).all())
        else:
            v = np.array(r["val"])
            bad += ["месяц %d: λ %s ≠ argmin val (ничья — больший)" % (a, r["lam"])] * (r["lam"] != K.LAMS_SC[max(i for i in range(3) if v[i] == v.min())])
        bad += ["месяц %d: c, m" % a] * (r["c"] != INF or r["m"] != 1.0)
    a, b = next(m for m in act if len(K.pool_np(m[0])) >= 252)
    C, Bd = K.prefix("b10f", parts, a)
    for tie in (False, True):
        fs = lambda V, k_, lam, mode: (stub_v(k_, None if tie else lam), 0.0, [], (1.0, 1.0), INF, 1.0)
        r, views, _, Vs, _ = K.spy_month("b10f", a, b, C, Bd, fit_set=fs)
        th, bb = BM.split(stub_v("joint", 1e-2), "joint")
        want = [float(np.mean(K.ell_ref(Vs[1].rv.numpy(), K.lnf_ref(Vs[1], BM.split(stub_v("joint", None if tie else l), "joint")[0], BM.split(stub_v("joint", None if tie else l), "joint")[1])))) for l in K.LAMS_SC]
        bad += ["tie=%s: val %s ≠ независимому %s" % (tie, r["val"], want)] * (not np.allclose(r["val"], want, rtol=0, atol=1e-12))
        bad += ["tie=%s: λ %s" % (tie, r["lam"])] * (r["lam"] != K.LAMS_SC[max(i for i in range(3) if want[i] == min(want))])
    return bad


def activity_problems() -> list:
    """Число активных месяцев и первая дата: b10, b10p, b10c, b10s — 75 с 2020-08-03; b10f — 100 с 2018-07-02, λ = 1e-2 при |P| < 252 (проход со стабами: подгонок нет)."""
    zero = lambda kind, vw, P, days, c0m: BWM.zero_res(P, c0m, True, "R")
    zero_sc = lambda kind, vw, P, days, c0m: BWM.zero_res(P, c0m, True, "SC")
    fm = lambda ctx, P, days, c0m, mode, rule="blocks": {**BWM.zero_res(P, c0m, True), "lam": 0.0}
    lv = RL.level_arrays("CK", x=K.cx().x)
    bad = []
    with K.patched(BW, month_r=zero, month_sc=zero_sc, lv_of=lambda *a: lv), K.patched(W, fit_month=fm):
        for var in K.VARS5:
            out = BW.walk(var)
            d = pd.DatetimeIndex(K.cx().x["d"])
            act = [d[a] for a, _, r in out if r["active"]]
            want = (100, "2018-07-02") if var == "b10f" else (75, "2020-08-03")
            bad += ["%s: активных %d, первая %s; нужно %s" % (var, len(act), act[0].date() if act else None, want)] * (len(act) != want[0] or str(act[0].date()) != want[1])
    return bad


def nest_problems() -> list:
    """Н1: b10c archive = rck.parquet побитно (2 месяца); Н2–Н4: force_zero = W5-G / rck побитно; Н3: π^base ≡ x1.pi при b ≠ 0; Н6: до первого активного месяца C = C⁰, π^base = архив."""
    cx, bad = K.cx(), []
    x, rck, w5 = cx.x, pd.read_parquet(W.R_DIR / "rck.parquet"), pd.read_parquet(RL.W5G)
    for a, b in K.active_ms("b10c")[:2]:
        r = BW.walk("b10c", state="archive", positions={a})[0][2]
        ok = K.eq(r["C"], rck["C"].to_numpy()[a:b]) and K.eq(r["theta"], rck[list(CM.NAMES["CK"])].to_numpy()[a]) and r["lam"] == rck["lam"].iloc[a] and K.eq(r["c"], rck["c"].iloc[a]) and K.eq(r["m"], rck["m"].iloc[a])
        bad += ["Н1 месяц %d" % a] * (not ok)
    for tag, var in (("Н2", "b10"), ("Н3", "b10p"), ("Н4", "b10s")):
        df = BW.assemble(var, BW.walk(var, force_zero=True))
        rf, rx, rp, rb = (rck["F"], rck["X1_R"], rck["pi"], rck["beta_gap"]) if var == "b10s" else (w5["F"], x["F"], x["pi"], w5["beta"])
        bad += [tag] * (not (K.eq(df["F"], rf) and K.eq(df["X1"], rx) and K.eq(df["pi"], rp) and K.eq(df["pi_base"], rp) and K.eq(df["beta_gap"], rb)))
    bad += ["Н3 π^base(b)"] * (not K.eq(BL.layers(x, x["C"], cx.gap, np.array([0.7, -1.2]))["pi_base"], x["pi"]))
    for var in K.VARS5:
        a0 = K.active_ms(var)[0][0]
        df = BW.assemble(var, BW.walk(var, positions={a for a, _ in W.month_bounds(cx) if a < a0}))
        ref = (rck["pi"], rck["F"]) if var == "b10s" else (x["pi"], w5["F"])
        bad += ["Н6 " + var] * (not (K.eq(df["C"].to_numpy()[:a0], BW.c0_of(var, cx)[:a0]) and K.eq(df["pi_base"].to_numpy()[:a0], ref[0].to_numpy()[:a0]) and K.eq(df["F"].to_numpy()[:a0], ref[1].to_numpy()[:a0]) and not df["active"].to_numpy()[:a0].any()))
    return bad


def key_problems(fn) -> list:
    """Ключ `_part` меняется при изменении содержимого любого из файлов: b10_walk, b10_walk_m, b10_model, b10_layers, r_loss, r_walk, r_walk_ctx, cm_model, cm_walk, cm_layers, de_e1_state, x1_w5_gap, v4_ntp_state."""
    need = ("s18/b10_walk", "s18/b10_walk_m", "s18/b10_model", "s18/b10_layers", "s18/r_loss", "s18/r_walk", "s18/r_walk_ctx", "s18/cm_model", "s18/cm_walk", "s18/cm_layers", "s15/de_e1_state", "s16/x1_w5_gap", "s11/v4_ntp_state")
    orig, base, bad = pathlib.Path.read_bytes, fn(), []
    for p in need:
        tail = p.split("/")[1] + ".py"
        with K.patched(pathlib.Path, read_bytes=lambda self, t=tail: orig(self) + (b"#" if self.name == t else b"")):
            bad += ["ключ не зависит от %s" % p] * (fn() == base)
    return bad

