"""Проверки S-B10-IMPL-2 (`b10_walk`): --check-nest (W.G2: Н1–Н4, Н6), --check-state (W.G3), --check-pit (W.G4). Только чтение; рабочий каталог — `$B10_CHK_WORK` (по умолчанию временный каталог ОС), в `data/` не пишет."""
from __future__ import annotations

import os
import pickle
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import b10_layers as BL
from models_v2.s18 import b10_model as BM
from models_v2.s18 import b10_walk as BW
from models_v2.s18 import cm_feat as CF
from models_v2.s18 import cm_model as CM
from models_v2.s18 import cm_walk_chk as CWC
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as W
from models_v2.s18.r_walk_ctx import Ctx

KEYS = ("lam", "w", "G", "c", "m", "theta", "b", "om", "spread")


def eq(a, b) -> bool:
    return bool(np.array_equal(np.asarray(a, float), np.asarray(b, float), equal_nan=True))


def work_dir(name: str) -> Path:
    return Path(os.environ.get("B10_CHK_WORK") or tempfile.gettempdir()) / ("b10chk_" + BW.code_key()) / name


def refs(var: str, cx, w5, rck) -> tuple:
    """Эталон вида: (F, X1, π, β) — W5-G / x1 (cfg8) или rck (у b10s)."""
    x = cx.x
    return (rck["F"], rck["X1_R"], rck["pi"], rck["beta_gap"]) if var == "b10s" else (w5["F"], x["F"], x["pi"], w5["beta"])


def first_active(var: str, cx) -> int:
    xd = pd.DatetimeIndex(cx.x["d"])
    for a, _ in W.month_bounds(cx):
        if (xd[a] >= BW.YA.ACTIVATION) if BW.VARS[var][1] == "SC" else len(RL.pool_of("CK", cx.D, cx.x, a)) >= W.MIN_POOL:
            return a
    raise SystemExit("нет активных месяцев")


def check_nest() -> list:
    cx, bad = BW.ctx(), []
    w5, rck, x = pd.read_parquet(RL.W5G), pd.read_parquet(W.R_DIR / "rck.parquet"), BW.ctx().x
    ok = W._same(W.assemble("rck", cx, BW.walk("b10c", state="archive")), rck)
    print("Н1: b10c (archive) + r_walk.assemble = rck.parquet побитно: %s" % ok)
    bad += ["Н1"] * (not ok)
    for tag, var in (("Н2", "b10"), ("Н3", "b10p"), ("Н4", "b10s")):
        df, (rf, rx, rp, rb) = BW.assemble(var, BW.walk(var, force_zero=True)), refs(var, cx, w5, rck)
        ok = eq(df["F"], rf) and eq(df["X1"], rx) and eq(df["pi"], rp) and eq(df["pi_base"], rp) and eq(df["beta_gap"], rb)
        print("%s: %s при force_zero: F, X1, π, β = эталон побитно: %s" % (tag, var, ok))
        bad += [tag] * (not ok)
    pb = BL.layers(x, x["C"], cx.gap, np.array([0.7, -1.2]))["pi_base"]
    print("Н3: π^base ≡ x1.pi при b = (0,7; −1,2) на cfg8: %s" % eq(pb, x["pi"]))
    bad += ["Н3 π^base(b)"] * (not eq(pb, x["pi"]))
    for var in BW.VARS:
        a0, c0, (rf, _, rp, _) = first_active(var, cx), BW.c0_of(var, cx), refs(var, cx, w5, rck)
        df = BW.assemble(var, BW.walk(var, positions={a for a, _ in W.month_bounds(cx) if a < a0}))
        k = np.arange(a0)
        ok = eq(df["C"].to_numpy()[k], c0[k]) and eq(df["pi_base"].to_numpy()[k], np.asarray(rp)[k]) and eq(df["F"].to_numpy()[k], np.asarray(rf)[k]) and not df["active"].to_numpy()[k].any()
        print("Н6: %s до первого активного месяца (%d дней): C = C⁰, π^base = архив, F = %s: %s" % (var, a0, "rck.F" if var == "b10s" else "W5-G", ok))
        bad += ["Н6 " + var] * (not ok)
    return bad


def prefix(var: str, cx, a: int, work: Path) -> tuple:
    """Выпущенные C и b дней < a из каталога возобновления."""
    c0 = BW.c0_of(var, cx)
    C, Bd = c0.copy(), np.zeros((len(c0), 2))
    for a2, b2 in W.month_bounds(cx):
        if a2 >= a:
            break
        r = pickle.loads((work / ("m%03d.pkl" % a2)).read_bytes())
        C[a2:b2], Bd[a2:b2] = r["C"], r["b"]
    return C, Bd


def active_months(var: str, cx, n: int) -> list:
    a0 = first_active(var, cx)
    return [a for a, _ in W.month_bounds(cx) if a >= a0][:n]


def check_state(n_act: int = 12) -> list:
    cx, bad, x = BW.ctx(), [], BW.ctx().x
    rck = pd.read_parquet(W.R_DIR / "rck.parquet")
    for var in BW.VARS:
        work, months = work_dir(var), active_months(var, cx, n_act)
        BW.walk(var, positions=set(months), work=work)
        ref_pi, c0, diff, ok = (rck["pi"] if var == "b10s" else x["pi"]).to_numpy(float), BW.c0_of(var, cx), 0, True
        for a in months:
            C, Bd = prefix(var, cx, a, work)
            used, ref = BW.lv_of(cx, c0, a, C, Bd), BL.state(BL.layers(x, C, cx.gap, Bd), cx.gap)
            ok &= all(eq(getattr(used, k), getattr(ref, k)) for k in ("pi", "lnb", "bg"))
            diff += not eq(used.pi[:a], x["pi"].to_numpy(float)[:a])
            ok &= eq(used.pi[:a], ref_pi[:a]) if var in ("b10p", "b10s") else True
        need = var in ("b10c", "b10")
        print("W.G3 %s: π, β обучения = layers над префиксом побитно: %s; месяцев с π ≠ x1.pi: %d из %d%s" % (var, ok, diff, len(months), "" if not need else " (нужно ≥ 1)"))
        bad += ["состояние " + var] * (not ok) + ["π ≡ x1.pi " + var] * (need and diff == 0)
    return bad


def same_res(r1: dict, r2: dict, keys) -> bool:
    return all(eq(r1[k], r2[k]) for k in keys)


def world(cx, xx, tab, after, seed):
    return Ctx("CK", CM.build_data(xx, CF.build(tab=CWC._spoil(tab, after, seed))), cx.lv, xx, cx.gap, cx.dp)


def block_fit(var: str, cx, a: int, C, Bd, T, lam: float):
    kind, proto, _ = BW.VARS[var]
    c0, s = BW.c0_of(var, cx), cx.x["s"].to_numpy(int)
    V = BM.view(cx.D, BW.lv_of(cx, c0, a, C, Bd), T, s, c0)
    return BW.fit_set(V, kind, lam, "plain" if proto == "SC" else "R")[0]


def rv_spoiled(cx, rows, rng):
    x2 = cx.x.copy()
    x2.loc[x2.index[np.asarray(rows)], "rv"] = rng.uniform(1.0, 1e3, len(rows))
    return x2


def spoil_rv(cx, rows, rng):
    x2 = rv_spoiled(cx, rows, rng)
    return Ctx("CK", CM.build_data(x2, CF.load_feat()), cx.lv, x2, cx.gap, cx.dp)


def pit_month(var: str, cx, a: int, b: int, work: Path, rng, tab) -> list:
    kind, proto, _ = BW.VARS[var]
    C, Bd, x = *prefix(var, cx, a, work), cx.x
    D0, dl = pd.DatetimeIndex(x["d"])[a], pd.DatetimeIndex(x["d"])[b - 1]
    base = pickle.loads((work / ("m%03d.pkl" % a)).read_bytes())
    mask = np.flatnonzero(np.asarray(pd.DatetimeIndex(x["t_plus"]) > D0))
    cb = world(cx, rv_spoiled(cx, mask, rng), tab, dl, 3)
    C2, B2 = C.copy(), Bd.copy()
    C2[a:], B2[a:] = rng.uniform(0.3, 3.0, len(C) - a), rng.normal(0, 1, (len(C) - a, 2))
    ra, rb, rc = (BW.fit_at(var, w, a, b, c, bb) for w, c, bb in ((world(cx, x, tab, D0, 2), C, Bd), (cb, C, Bd), (cx, C2, B2)))
    ok = (same_res(base, ra, KEYS), same_res(base, rb, KEYS + ("C",)), same_res(base, rc, KEYS + ("C",)))
    P = BW.YA.closed_pool(pd.DatetimeIndex(x["t_plus"]), pd.DatetimeIndex(x["d"]), D0) if proto == "SC" else RL.pool_of("CK", cx.D, x, a)
    sets = [(P[:-126], P[-126:], 1e-3)] if proto == "SC" else [(T, Vb, 1e-1) for T, Vb in W.blocks(P)]
    okv = all(eq(block_fit(var, cx, a, C, Bd, T, lam), block_fit(var, spoil_rv(cx, Vb, rng), a, C, Bd, T, lam)) for T, Vb, lam in sets)
    print("PIT %s %s: порча сессий > D: %s; порча > конца месяца и RV пар t⁺ > D: %s; замена заполнителя: %s; порча RV V_b (%s): %s; λ* = %s" % (
        var, D0.date(), ok[0], ok[1], ok[2], "последние 126 P" if proto == "SC" else "блоки", okv, base["lam"]))
    return [var + " " + str(D0.date())] * (not (all(ok) and okv))


def check_pit(n_months: int = 3, seed: int = 0, pool: int = 30) -> list:
    cx, rng, tab, bad = BW.ctx(), np.random.default_rng(seed), CF.load_c(), []
    mb = dict(W.month_bounds(cx))
    for var in BW.VARS:
        cand = [a for a in active_months(var, cx, pool) if a in mb and (len(BW.YA.closed_pool(pd.DatetimeIndex(cx.x["t_plus"]), pd.DatetimeIndex(cx.x["d"]), pd.DatetimeIndex(cx.x["d"])[a])) >= 252)]
        months = sorted(int(k) for k in rng.choice(cand, n_months, replace=False))
        work = work_dir(var)
        BW.walk(var, positions=set(months), work=work)
        for a in months:
            bad += pit_month(var, cx, a, mb[a], work, rng, tab)
    return bad


def main(argv: list) -> int:
    f = {"--check-nest": check_nest, "--check-state": check_state, "--check-pit": check_pit}
    k = [a for a in argv if a in f]
    if not k:
        raise SystemExit("укажите --check-nest, --check-state, --check-pit или --status")
    bad = f[k[0]]()
    print("%s: %s" % (k[0], "ok" if not bad else "FAIL " + "; ".join(bad)))
    return 1 if bad else 0
