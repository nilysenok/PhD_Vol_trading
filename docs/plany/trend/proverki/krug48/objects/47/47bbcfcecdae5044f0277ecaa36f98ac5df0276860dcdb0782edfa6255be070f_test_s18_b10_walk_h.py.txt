"""S-B10-IMPL-2 (Ж-260), тестировщик: средства и детекторы состояния / выборок / сборки `b10_walk` (список замечаний: на честном коде пуст). Эталоны — независимый numpy (разд. 1.1, 1.3, 1.4); на диск не пишет."""
from __future__ import annotations

import contextlib
import functools

import torch  # noqa: I001  (первым: потоки torch, класс № 152)

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from models_v2.s11 import v4_ntp_state as NTP
from models_v2.s15 import de_e1_state as E1
from models_v2.s16 import x1_w5_gap as W5
from models_v2.s18 import b10_layers as BL
from models_v2.s18 import b10_model as BM
from models_v2.s18 import b10_walk as BW
from models_v2.s18 import b10_walk_m as BWM
from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as W

torch.set_num_threads(1)
INF, VARS5, LAMS_SC = float("inf"), ("b10", "b10p", "b10f", "b10c", "b10s"), (1e-4, 1e-3, 1e-2)


@contextlib.contextmanager
def patched(obj, **kw):
    old = {k: getattr(obj, k) for k in kw}
    for k, v in kw.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)


cx = functools.lru_cache(maxsize=1)(BW.ctx)


@functools.lru_cache(maxsize=1)
def mb():
    return W.month_bounds(cx())


def eq(a, b) -> bool:
    return bool(np.array_equal(np.asarray(a, float), np.asarray(b, float), equal_nan=True))


def pool_np(a: int) -> np.ndarray:
    """Независимый пул: пары t⁺ ≤ d[a], по возрастанию t⁺."""
    x = cx().x
    tp, d = x["t_plus"].to_numpy("datetime64[ns]"), x["d"].to_numpy("datetime64[ns]")[a]
    p = np.flatnonzero(tp <= d)
    return p[np.argsort(tp[p], kind="stable")]


def active_ms(var: str) -> list:
    """Активные месяцы по разд. 4.1: SC — с 2018-07-02, R — |P| ≥ 630."""
    d = cx().x["d"]
    return [(a, b) for a, b in mb() if (pd.Timestamp(d.iloc[a]) >= pd.Timestamp("2018-07-02") if BW.VARS[var][1] == "SC" else len(pool_np(a)) >= 630)]


@functools.lru_cache(maxsize=None)
def walk_k(var: str, k: int = 3) -> tuple:
    """Реальный проход по месяцам до k-го активного включительно (кэш)."""
    last = active_ms(var)[k - 1][0]
    return tuple(BW.walk(var, positions={a for a, _ in mb() if a <= last}))


def prefix(var: str, parts, a: int) -> tuple:
    C = BW.c0_of(var, cx()).copy()
    Bd = np.zeros((len(C), 2))
    for a2, b2, r in parts:
        if a2 >= a:
            break
        C[a2:b2], Bd[a2:b2] = r["C"], r["b"]
    return C, Bd


def spy_month(var: str, a: int, b: int, C, Bd, world=None, **extra):
    """fit_at с записью: (res, выборки BM.view, lv, представления, вызовы fit_set). `extra` — подмены в BWM."""
    views, lvs, Vs, fits = [], [], [], []
    ov, ofs, octx = BM.view, BWM.fit_set, BW.Ctx

    def view(D, lv, sel, s, c0=None):
        V = ov(D, lv, sel, s, c0)
        views.append(np.asarray(sel).copy())
        lvs.append(lv)
        Vs.append(V)
        return V

    def fs(V, kind, lam, mode):
        r = (extra.get("fit_set") or ofs)(V, kind, lam, mode)
        fits.append((V, kind, lam, mode, r))
        return r

    def ctxw(*args, **kw):
        lvs.append(args[2])
        return octx(*args, **kw)
    with patched(BM, view=view), patched(BWM, fit_set=fs), patched(BW, Ctx=ctxw):
        res = BW.fit_at(var, world or cx(), a, b, C, Bd)
    return res, views, lvs, Vs, fits


def omega_ref(V) -> tuple:
    pi, s = V.l_pi.numpy(), V.s.numpy()
    act = pi * (1.0 - pi) * (np.log(V.c0.numpy()) - V.l_lnb.numpy())
    den = float(np.sqrt(np.mean(pi ** 2)))
    return tuple(float(np.sqrt(np.mean(act[s == k] ** 2))) / den if (s == k).any() else 0.0 for k in (0, 1))


def lnf_ref(V, th, b) -> np.ndarray:
    """ln F разд. 1.1: ветка π̃ = π^base при b_s = 0; th None — C = C⁰."""
    pi, s, b = V.l_pi.numpy(), V.s.numpy(), np.asarray(b, float)
    lnc = np.log(V.c0.numpy()) + (0.0 if th is None else np.log(CM.forward(torch.as_tensor(np.asarray(th, float)), V, "CK")["M"].numpy()))
    bs = b[s]
    pt = np.where(bs == 0.0, pi, expit(logit(pi) + bs))
    return (1.0 - pt) * V.l_lnb.numpy() + pt * lnc + V.l_bg.numpy()


def ell_ref(rv, lnf):
    return rv * np.exp(-lnf) + lnf - np.log(rv) - 1.0


def structure_problems(var: str, a: int, b: int, C, Bd, world=None) -> list:
    """Выборки и подгонки месяца: R — T_b/V_b по P, затем P; SC — P[:-126], P[-126:], P; ω, c, m по своему множеству; режим потери; финал содержит пару t⁺ = D."""
    kind, proto, _ = BW.VARS[var]
    res, views, _, _, fits = spy_month(var, a, b, C, Bd, world)
    P, bad, days = pool_np(a), [], np.arange(a, b)
    if proto == "R":
        exp = [s for j in range(3) for s in (P[: len(P) - 126 * (3 - j)], P[len(P) - 126 * (3 - j): len(P) - 126 * (2 - j)])]
    else:
        exp = [P[:-126], P[-126:]] if len(P) >= 252 else []
    for i, s in enumerate(exp):
        bad += ["выборка %d: %s пар вместо %d" % (i, len(views[i]) if i < len(views) else "нет", len(s))] * (i >= len(views) or not eq(views[i], s))
    for v in views[len(exp):]:
        bad += ["финальная/день-выборка: %d пар, не P (%d) и не дни" % (len(v), len(P))] * (not (eq(v, P) or eq(v, days)))
    bad += ["пара с t⁺ = D не в финальной подгонке"] * (len(views) > len(exp) and not any(eq(v, P) for v in views[len(exp):]))
    for V, k, lam, mode, r in fits:
        bad += ["режим %s вместо %s" % (mode, "R" if proto == "R" else "plain")] * (mode != ("R" if proto == "R" else "plain"))
        bad += ["ω не по своему множеству"] * (not np.allclose(r[3], omega_ref(V), rtol=1e-12, atol=1e-15))
        if mode == "R":
            x0 = V.rv.numpy() / np.exp(lnf_ref(V, None, np.zeros(2)))
            bad += ["c, m не по своему множеству"] * (not np.allclose(r[4:], RL.clip_stats(x0, np.arange(len(x0))), rtol=1e-12))
    return bad


def state_problems(var: str, k: int = 3) -> list:
    """W.G3: π, ln B, β обучения месяца = слои над выпущенным префиксом (независимо: E1.run, calib, W5.walk); π = π^base (не π̃); у b10c, b10 хотя бы в одном месяце π ≠ x1.pi."""
    x, gap, bad, differ = cx().x, cx().gap, [], 0
    parts = walk_k(var, k)
    for a, b in active_ms(var)[1:k]:
        C, Bd = prefix(var, parts, a)
        _, _, lvs, _, _ = spy_month(var, a, b, C, Bd)
        lv, Bp, Cp = lvs[0], Bd.copy(), C.copy()
        Cp[a:], Bp[a:] = BW.c0_of(var, cx())[a:], 0.0
        B, s = x["M"].to_numpy(float), x["s"].to_numpy(int)
        pb = E1.run(x["rv"].to_numpy(float), B, Cp, s, x["d"].to_numpy(), x["t_plus"].to_numpy())["pi"]
        bsel = np.broadcast_to(Bp, (len(pb), 2))[np.arange(len(pb)), s]
        pt = np.where(bsel == 0.0, pb, expit(logit(pb) + bsel))
        w = W5.walk(x["d"], x["t_plus"], x["rv"], NTP.combine(B, Cp, pt), gap, base_name="X1")
        bg = np.where((np.asarray(gap) == 1) & w["refit_date"].notna().to_numpy(), w["beta"].to_numpy(float), 0.0)
        ok = eq(lv.pi[:a], pb[:a]) and eq(lv.lnb[:a], np.log(B)[:a]) and eq(lv.bg[:a], bg[:a])
        bad += ["месяц %d: состояние обучения ≠ слои над префиксом" % a] * (not ok)
        differ += not eq(lv.pi[:a], x["pi"].to_numpy(float)[:a])
        if var in ("b10p", "b10s"):
            ref = x["pi"].to_numpy(float) if var == "b10p" else pd.read_parquet(W.R_DIR / "rck.parquet")["pi"].to_numpy(float)
            bad += ["месяц %d: π^base ≠ %s" % (a, "x1.pi" if var == "b10p" else "rck.pi")] * (not eq(lv.pi[:a], ref[:a]))
    return bad + ["π обучения ≡ x1.pi во всех месяцах (архив подставлен)"] * (var in ("b10c", "b10") and differ == 0)


def assemble_problems(var: str, parts) -> list:
    """Сборка: π = calib, π^base = E1.run, X1 = combine, F = W5.walk над X1, C = C⁰·𝓜(θ), (θ, b) ≡ 0 ⇔ λ* = 0 / не активен, границы, b10c: b ≡ 0, b10p: θ ≡ 0."""
    x, gap, bad = cx().x, cx().gap, []
    df, c0 = BW.assemble(var, list(parts)), BW.c0_of(var, cx())
    B, s, bd = x["M"].to_numpy(float), x["s"].to_numpy(int), df[list(BM.NAMES_B)].to_numpy(float)
    C = df["C"].to_numpy(float)
    pb = E1.run(x["rv"].to_numpy(float), B, C, s, x["d"].to_numpy(), x["t_plus"].to_numpy())["pi"]
    bs = bd[np.arange(len(bd)), s]
    pt = np.where(bs == 0.0, pb, expit(logit(pb) + bs))
    x1 = NTP.combine(B, C, pt)
    w = W5.walk(x["d"], x["t_plus"], x["rv"], x1, gap, base_name="X1")
    for name, got, want in (("pi_base", df["pi_base"], pb), ("pi", df["pi"], pt), ("X1", df["X1"], x1), ("F", df["F"], w["F"]), ("beta_gap", df["beta_gap"], w["beta"])):
        bad += ["%s ≠ независимому расчёту" % name] * (not eq(got, want))
    for a, b, r in parts:
        th, act = df[list(CM.NAMES["CK"])].to_numpy(float)[a], bool(df["active"].iloc[a])
        zero = not th.any() and not bd[a].any()
        bad += ["месяц %d: (θ, b) ≡ 0 ≠ (λ* ∈ {0, nan})" % a] * (zero != (not act or r["lam"] == 0.0))
        if th.any():
            V = cx().D.view(np.arange(a, b))
            bad += ["месяц %d: C ≠ C⁰·𝓜(θ)" % a] * (not np.allclose(C[a:b], c0[a:b] * CM.forward(torch.as_tensor(th), V, "CK")["M"].numpy(), rtol=1e-12))
        else:
            bad += ["месяц %d: θ = 0, но C ≠ C⁰ копией" % a] * (not eq(C[a:b], c0[a:b]))
        lo, hi = np.array(CM.bounds("CK")).T
        bad += ["месяц %d: θ, b вне границ" % a] * bool((th < lo).any() or (th > hi).any() or (abs(bd[a]) > 3.0).any())
    bad += ["b10c: b ≠ 0"] * (var == "b10c" and bool(bd.any())) + ["b10p: θ ≠ 0"] * (var == "b10p" and bool(df[list(CM.NAMES["CK"])].to_numpy().any()))
    return bad
