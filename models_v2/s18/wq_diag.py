"""W6-Q, стадия А: диагностика цены подгонки в нулевом мире B8 (Ж-282 п. 1; `docs/otchety/harj_struct/W6/Q/DIAG_B8.md`).
Статус: DEVELOPMENT. Только синтетика: реальные календарь, F⁰ = S-RCK, состояние склада K `wk-1`; RV_syn = F⁰·e^ε (`wk_syn`, `wp_syn`). Реальная RV t⁺ не используется.
Месяцы, пул, T, R, стандартизация z̃, z̃²/sd_T, калибровка k_T и обрезка h — боевые функции (`r_loss.pool_of("CK")`, `wk_model.std/fit_point/calibrate`, `wp_walk.design`), импорт без правки.
- Решётка (λ_L, λ_Q), два пути: Q1 — QLIKE уровня (точка, Ньютон), Q2 — гребень МНК ln U (σ постоянна, тождество B5 P2; штраф в единицах сжатия s = 1/(1 + 2λ)).
  Для каждой точки: цена на нуле по 50 реализациям (среднее, sd, sd среднего 5, P(B8 > 0,50 %) по нормали, число групп из 5 с B8 > 0,50 %),
  аналитическое ожидание цены (Var·xᵀA⁻¹HA⁻¹x/n по блокам: уровень, наклоны, квадраты, перекрёстный), миры с сигналом — QLIKE, доля выигрыша оракула, доля разрыва K1a(λ_L) → оракул, закрытая квадратами.
- Лестница: K1d, K1a и его части (уровень, наклоны, без обрезки h, без обрезки z̃), шумовые столбцы (гауссовы — число параметров, χ² — форма хвоста), P1, P1s, P2.
Флаги: `--anchor` (якоря к боевым проходам), `--write` (отказ, если CSV есть), `--check` (пересчёт и сверка с CSV ≤ 1e-9; только чтение).
Запуск: python3 -W ignore -m models_v2.s18.wq_diag --anchor | --write | --check"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import hashlib  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402

from models_v2.s16 import x1_ya_walk as YA  # noqa: E402
from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import r_walk as RW  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import wk_data as WKD  # noqa: E402
from models_v2.s18 import wk_model as M  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402
from models_v2.s18 import wk_walk as WK  # noqa: E402
from models_v2.s18 import wp_model as PM  # noqa: E402
from models_v2.s18 import wp_syn as S  # noqa: E402
from models_v2.s18 import wp_walk as W  # noqa: E402

OUTD = WKD.ROOT / "docs/otchety/harj_struct/W6/Q"
FILES = {k: OUTD / ("DIAG_B8_%s.csv" % k.upper()) for k in ("grid", "ladder", "seeds")}
SEEDS_NULL, SEEDS_SIG, NOISE0 = tuple(range(1000, 1050)), tuple(range(1100, 1110)), 5000
LL = (1e-3, 0.03, 0.1, 0.25, 0.5, 1.0, 2.0, np.inf)
LQ = (1e-3, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, np.inf)
S0, THR, TOL_NEWTON = 0.5, 0.50, 1e-6
VARU, Q0 = float(np.exp(S0 ** 2) - 1.0), S0 ** 2 / 2.0


def ql(u):
    return u - np.log(u) - 1.0


def load():
    D = WK.load(st=WKD.load(WKD.OUT))
    x, mask, Z = D["x"], D["masks"]["main"], D["Z"]["main"]
    pos, mo = YA.month_starts(x["d"]), []
    for a, b in zip(pos, pos[1:] + [len(x)]):
        P = np.asarray(RL.pool_of("CK", None, x, a), int)
        if len(P) < RW.MIN_POOL:
            continue
        T, R = P[~mask[P]], np.arange(a, b)
        R = R[~mask[R]]
        if not len(R):                              # месяц из одних строк маски (F = F⁰) — прогнозов нет
            continue
        XT, XR = M.std(Z[T], Z[R])
        QT, QR = W.design(XT, XR, "scale")
        RT, RR = W.design(XT, XR, "on")
        mo.append(dict(T=T, R=R, XT=XT, XR=XR, QT=QT, QR=QR, RT=RT, RR=RR))
    rows = np.concatenate([m["R"] for m in mo])
    return D, mo, rows


def cols(lL, lQ):
    c = [0] + ([1, 2, 3] if np.isfinite(lL) else []) + ([4, 5, 6] if np.isfinite(lQ) else [])
    lam = np.array([0.0] + [lL] * (3 if np.isfinite(lL) else 0) + [lQ] * (3 if np.isfinite(lQ) else 0))
    return c, lam


def newton(X, U, lam):
    th = np.zeros(X.shape[1])
    th[0] = np.log(np.mean(U))
    f = lambda t: float(np.mean(U * np.exp(-(X @ t)) + X @ t) + lam @ (t * t))  # noqa: E731
    fv = f(th)
    for _ in range(100):
        q = U * np.exp(-(X @ th))
        gr = X.T @ (1.0 - q) / len(U) + 2.0 * lam * th
        if np.max(np.abs(gr)) < 1e-13:
            return th
        st = np.linalg.solve((X * q[:, None]).T @ X / len(U) + np.diag(2.0 * lam), gr)
        t = 1.0
        while f(th - t * st) > fv and t > 1e-10:
            t *= 0.5
        th = th - t * st
        fv = f(th)
        if np.max(np.abs(t * st)) < 1e-15:
            return th
    raise SystemExit("newton: не сошёлся — отказ")


def fit_grid(m, U, e, lL, lQ, path):
    """-> ln A на R (боевые калибровка и обрезка)."""
    c, lam = cols(lL, lQ)
    T = m["T"]
    if len(c) == 1:
        return M.calibrate(np.zeros(len(T)), U[T], np.zeros(len(m["R"])))[0]
    XT, XR = m["QT"][:, c], m["QR"][:, c]
    if path == "Q1":
        th = newton(XT, U[T], lam)
    else:
        th = np.linalg.solve(XT.T @ XT / len(T) + np.diag(2.0 * lam), XT.T @ e[T] / len(T))
    return M.calibrate(XT @ th, U[T], XR @ th)[0]


def cost(U, lnA, rows):
    u = U[rows]
    return 100.0 * (ql(u * np.exp(-lnA[rows])).mean() / ql(u).mean() - 1.0)


def analytic(mo, rows, lL, lQ, path):
    """Ожидаемая цена на нуле, % к F⁰, по блокам: (уровень, наклоны, квадраты, перекрёстный, всего); 2-й порядок, без обрезки h."""
    c, lam = cols(lL, lQ)
    acc, n = np.zeros(4), 0
    for m in mo:
        XT, XR = m["QT"][:, c], m["QR"][:, c]
        nT, mu = len(XT), XT[:, 1:].mean(0)
        CT, CR = XT[:, 1:] - mu, XR[:, 1:] - mu
        lev = VARU / nT * len(XR)
        if CT.shape[1] == 0:
            acc[0] += lev
            n += len(XR)
            continue
        H = CT.T @ CT / nT
        Ai = np.linalg.inv(H + np.diag(2.0 * lam[1:]))
        C = (VARU if path == "Q1" else S0 ** 2) * Ai @ H @ Ai / nT
        il = [i for i, j in enumerate(c[1:]) if j <= 3]
        iq = [i for i, j in enumerate(c[1:]) if j >= 4]
        tl = np.einsum("ri,ij,rj->r", CR[:, il], C[np.ix_(il, il)], CR[:, il]).sum() if il else 0.0
        tq = np.einsum("ri,ij,rj->r", CR[:, iq], C[np.ix_(iq, iq)], CR[:, iq]).sum() if iq else 0.0
        tx = 2.0 * np.einsum("ri,ij,rj->r", CR[:, il], C[np.ix_(il, iq)], CR[:, iq]).sum() if il and iq else 0.0
        acc += [lev, tl, tq, tx]
        n += len(XR)
    a = 100.0 * acc / n / 2.0 / Q0
    return list(a) + [float(a.sum())]


def worlds(D):
    sc = D["F0"] * np.exp((KS.scale_sigma(D) ** 2 - KS.SIG_S ** 2) / 2.0)
    return {"lin": (S.linw, S.oracle(D, S.G_L)), "quad": (S.quadw, S.oracle(D, S.G_Q)), "scale": (KS.scale, sc)}


def grid(D, mo, rows):
    N, out, seeds = len(D["F0"]), [], []
    W_ = worlds(D)
    for path in ("Q1", "Q2"):
        for lL in LL:
            for lQ in LQ:
                r = dict(path=path, lam_L=lL, lam_Q=lQ)
                cs = []
                for sd in SEEDS_NULL:
                    U = KS.null(D, sd) / D["F0"]
                    lnA = np.zeros(N)
                    for m in mo:
                        lnA[m["R"]] = fit_grid(m, U, np.log(U), lL, lQ, path)
                    cs.append(cost(U, lnA, rows))
                    seeds.append(dict(kind="grid", variant="%s_%g_%g" % (path, lL, lQ), seed=sd, cost=cs[-1]))
                cs = np.array(cs)
                g5 = cs.reshape(10, 5).mean(1)
                sd5 = cs.std(ddof=1) / np.sqrt(5)
                r.update(null_mean=cs.mean(), null_sd=cs.std(ddof=1), null_sd5=sd5, p_b8_fail=float(1 - norm.cdf((THR - cs.mean()) / sd5)),
                         groups_over=int((g5 > THR).sum()), groups_max=float(g5.max()), groups_min=float(g5.min()))
                r.update(dict(zip(("an_level", "an_lin", "an_quad", "an_cross", "an_total"), analytic(mo, rows, lL, lQ, path))))
                for wn, (gen, orc) in W_.items():
                    q0, qo, qv = [], [], []
                    for sd in SEEDS_SIG:
                        rv = gen(D, sd)
                        U = rv / D["F0"]
                        lnA = np.zeros(N)
                        for m in mo:
                            lnA[m["R"]] = fit_grid(m, U, np.log(U), lL, lQ, path)
                        q0.append(ql(U[rows]).mean())
                        qo.append(ql(rv[rows] / orc[rows]).mean())
                        qv.append(ql(U[rows] * np.exp(-lnA[rows])).mean())
                    q0, qo, qv = map(np.array, (q0, qo, qv))
                    seeds += [dict(kind="signal_" + wn, variant="%s_%g_%g" % (path, lL, lQ), seed=sd, cost=100 * (b / a - 1), gain_share=(a - b) / (a - c))
                              for sd, a, b, c in zip(SEEDS_SIG, q0, qv, qo)]
                    r.update({"%s_q0" % wn: q0.mean(), "%s_qorc" % wn: qo.mean(), "%s_qvar" % wn: qv.mean(), "%s_vs_F0_pct" % wn: 100 * (qv.mean() / q0.mean() - 1),
                              "%s_gain_share" % wn: float(np.mean((q0 - qv) / (q0 - qo)))})
                out.append(r)
        print("grid %s: готово" % path, flush=True)
    G = pd.DataFrame(out)
    for path in ("Q1", "Q2"):                       # доля разрыва «линейная часть того же λ_L → оракул», закрытая квадратами
        for lL in LL:
            k = (G.path == path) & (G.lam_L == lL)
            base = G[k & np.isinf(G.lam_Q)]
            for wn in ("lin", "quad", "scale"):
                ql_, qo = float(base["%s_qvar" % wn].iloc[0]), float(base["%s_qorc" % wn].iloc[0])
                G.loc[k, "%s_quad_beyond_lin" % wn] = (ql_ - G.loc[k, "%s_qvar" % wn]) / (ql_ - qo)
    return G, seeds


def _dec(m, th, k, lq):
    """Разложение δ = ln A по частям (центрирование по T): уровень', наклоны', квадраты', остаток (обрезка h)."""
    XT, XR = (m["QT"], m["QR"]) if lq else (m["XT"], m["XR"])
    mu = XT[:, 1:].mean(0)
    lev = k + th[0] + mu @ th[1:]
    lin = (XR[:, 1:4] - mu[:3]) @ th[1:4]
    qd = (XR[:, 4:] - mu[3:]) @ th[4:] if lq else np.zeros(len(XR))
    return lev, lin, qd


def ladder(D, mo, rows):
    N = len(D["F0"])
    names = ("F0", "K1d", "K1a", "K1a_level", "K1a_slopes", "K1a_noclip_h", "K1a_noclip_z", "K1d+3gauss", "K1a+3gauss", "K1a+3chi2", "P1", "P1s", "P1s_noclip_h", "P2")
    C = {k: [] for k in names}
    dd = {k: [] for k in ("K1a", "P1s")}
    for sd in SEEDS_NULL:
        U = KS.null(D, sd) / D["F0"]
        e = np.log(U)
        rng = np.random.default_rng(NOISE0 + sd)
        G, Cq = rng.standard_normal((N, 3)), rng.standard_normal((N, 3))
        chi = (Cq ** 2 - 1.0) / np.sqrt(2.0)
        L = {k: np.zeros(N) for k in names}
        parts = {k: [np.zeros(N) for _ in range(3)] for k in dd}
        for m in mo:
            T, R, XT, XR = m["T"], m["R"], m["XT"], m["XR"]
            L["K1d"][R] = M.calibrate(np.zeros(len(T)), U[T], np.zeros(len(R)))[0]
            g = M.fit_point(XT, U[T])
            L["K1a"][R], k, _ = M.calibrate(XT @ g, U[T], XR @ g)
            L["K1a_level"][R] = k + g[0]
            L["K1a_slopes"][R] = L["K1a"][R] - (k + g[0])
            L["K1a_noclip_h"][R] = k + XR @ g
            for i, v in enumerate(_dec(m, g, k, False)):
                parts["K1a"][i][R] = v
            z, zr = D["Z"]["main"][T], D["Z"]["main"][R]
            mu, sdv = z.mean(0), z.std(0, ddof=1)
            XTn = np.hstack([np.ones((len(T), 1)), (z - mu) / sdv])
            XRn = np.hstack([np.ones((len(R), 1)), (zr - mu) / sdv])
            g = M.fit_point(XTn, U[T])
            L["K1a_noclip_z"][R] = M.calibrate(XTn @ g, U[T], XRn @ g)[0]
            GT, GR = M.std(G[T], G[R])
            g = M.fit_point(GT, U[T])
            L["K1d+3gauss"][R] = M.calibrate(GT @ g, U[T], GR @ g)[0]
            AT, AR = np.hstack([XT, GT[:, 1:]]), np.hstack([XR, GR[:, 1:]])
            g = M.fit_point(AT, U[T])
            L["K1a+3gauss"][R] = M.calibrate(AT @ g, U[T], AR @ g)[0]
            s = chi[T].std(0, ddof=1)
            AT, AR = np.hstack([XT, chi[T] / s]), np.hstack([XR, chi[R] / s])
            g = M.fit_point(AT, U[T])
            L["K1a+3chi2"][R] = M.calibrate(AT @ g, U[T], AR @ g)[0]
            g = M.fit_point(m["RT"], U[T])
            L["P1"][R] = M.calibrate(m["RT"] @ g, U[T], m["RR"] @ g)[0]
            g = M.fit_point(m["QT"], U[T])
            L["P1s"][R], k, _ = M.calibrate(m["QT"] @ g, U[T], m["QR"] @ g)
            L["P1s_noclip_h"][R] = k + m["QR"] @ g
            for i, v in enumerate(_dec(m, g, k, True)):
                parts["P1s"][i][R] = v
            p = PM.fit_dist2(m["RT"], m["RT"][:, :1], e[T])
            L["P2"][R] = M.calibrate(PM.shape("dist2", p, m["RT"], m["RT"][:, :1]), U[T], PM.shape("dist2", p, m["RR"], m["RR"][:, :1]))[0]
        for kname in names:
            C[kname].append(cost(U, L[kname], rows))
        for kname, base in (("K1a", "K1a"), ("P1s", "P1s")):
            lv, li, qd = (v[rows] for v in parts[kname])
            tot = L[base][rows]
            a = [np.mean(lv ** 2), np.mean(li ** 2), np.mean(qd ** 2), 2 * np.mean(li * qd)]
            dd[kname].append(a + [np.mean(tot ** 2) - sum(a), np.mean(tot ** 2)])     # «прочее» — перекрёстные с уровнем (сдвиг R от T) и обрезка h
    out, seeds = [], []
    for kname in names:
        c = np.array(C[kname])
        g5 = c.reshape(10, 5).mean(1)
        r = dict(variant=kname, null_mean=c.mean(), null_sd=c.std(ddof=1), null_sd5=c.std(ddof=1) / np.sqrt(5), groups_over=int((g5 > THR).sum()), groups_min=g5.min(), groups_max=g5.max())
        if kname in dd:
            r.update(dict(zip(("md2_level", "md2_lin", "md2_quad", "md2_cross_lq", "md2_other", "md2_total"), np.mean(dd[kname], 0))))
        out.append(r)
        seeds += [dict(kind="ladder", variant=kname, seed=sd, cost=v) for sd, v in zip(SEEDS_NULL, c)]
    return pd.DataFrame(out), seeds


def snapshot() -> dict:
    fs = [REG.CKPT, REG.TRIALS] + [p for d in (WK.OUT, W.OUT, WKD.ROOT / "docs/otchety/harj_struct/W5/P") for p in sorted(d.rglob("*")) if p.is_file()]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in fs}


def anchor() -> list:
    D, mo, rows = load()
    bad, Ds = [], KS.with_rv(D, KS.null(D, SEEDS_NULL[0]))
    U, N = Ds["rv"] / Ds["F0"], len(D["F0"])

    def battle(mod, var):
        out = np.zeros(N)
        for a, b, r in mod.walk(Ds, var):
            if r["lnA"] is not None:
                out[a:b] = r["lnA"]
        return out
    mine = {k: np.zeros(N) for k in ("K1a", "K1d", "P1", "P1s", "n_K1a", "n_P1s", "q2")}
    p2 = W.walk(Ds, "wp2")
    for m in mo:
        T, R = m["T"], m["R"]
        g = M.fit_point(m["XT"], U[T])
        mine["K1a"][R] = M.calibrate(m["XT"] @ g, U[T], m["XR"] @ g)[0]
        mine["K1d"][R] = M.calibrate(np.zeros(len(T)), U[T], np.zeros(len(R)))[0]
        g = M.fit_point(m["RT"], U[T])
        mine["P1"][R] = M.calibrate(m["RT"] @ g, U[T], m["RR"] @ g)[0]
        g = M.fit_point(m["QT"], U[T])
        mine["P1s"][R] = M.calibrate(m["QT"] @ g, U[T], m["QR"] @ g)[0]
        mine["n_K1a"][R] = fit_grid(m, U, np.log(U), 1e-3, np.inf, "Q1")
        mine["n_P1s"][R] = fit_grid(m, U, np.log(U), 1e-3, 1e-3, "Q1")
        r = next(r for a, b, r in p2 if a <= R[0] < b)
        s2 = float(np.exp(2.0 * r["p"][7]))
        lam = np.r_[0.0, np.full(6, M.LAM * s2)]
        XT = m["RT"]
        th = np.linalg.solve(XT.T @ XT / len(T) + np.diag(2.0 * lam), XT.T @ np.log(U[T]) / len(T))
        mine["q2"][R] = M.calibrate(XT @ th, U[T], m["RR"] @ th)[0]
    ref = {"K1a": battle(WK, "wk1a"), "K1d": battle(WK, "wk1d"), "P1": battle(W, "wp1"), "P1s": battle(W, "wp1s")}
    for k, v in ref.items():
        ok = np.array_equal(mine[k], v)
        print("anchor: %s = боевой проход побитно: %s" % (k, ok))
        bad += [] if ok else ["%s ≠ боевому" % k]
    p2l = np.zeros(N)
    for a, b, r in p2:
        if r["lnA"] is not None:
            p2l[a:b] = r["lnA"]
    for k, v, ref_ in (("Ньютон (1e-3, ∞) к K1a", mine["n_K1a"], ref["K1a"]), ("Ньютон (1e-3, 1e-3) к P1s", mine["n_P1s"], ref["P1s"]), ("Q2 замкнутая форма (κ = λσ̂²) к P2", mine["q2"], p2l)):
        d = float(np.max(np.abs(v - ref_)))
        print("anchor: %s: max |Δ ln A| %.2e (допуск %.0e)" % (k, d, TOL_NEWTON))
        bad += [] if d <= TOL_NEWTON else ["%s: %.2e > %.0e" % (k, d, TOL_NEWTON)]
    print("anchor: активных строк вне маски %d, месяцев %d" % (len(rows), len(mo)))
    # Разбор причины (добавлено после первого запуска 14:30): те же цели боевых функций, L-BFGS-B со строгими допусками вместо OPT.
    from scipy.optimize import minimize
    tight = dict(maxiter=20000, ftol=1e-16, gtol=1e-14)
    t1, t2 = np.zeros(N), np.zeros(N)
    for m in mo:
        T, R = m["T"], m["R"]
        th0 = np.zeros(7)
        th0[0] = np.log(np.mean(U[T]))
        g = minimize(M._obj_point, th0, args=(m["QT"], U[T], M.LAM), jac=True, method="L-BFGS-B", options=tight).x
        t1[R] = M.calibrate(m["QT"] @ g, U[T], m["QR"] @ g)[0]
        e = np.log(U[T])
        b0 = np.linalg.lstsq(m["RT"], e, rcond=None)[0]
        th = minimize(PM._obj_dist2, np.r_[b0, np.log(np.std(e - m["RT"] @ b0))], args=(m["RT"], m["RT"][:, :1], e, M.LAM), jac=True, method="L-BFGS-B", options=tight).x
        t2[R] = M.calibrate(m["RT"] @ th[:7], U[T], m["RR"] @ th[:7])[0]
    print("разбор: строгий L-BFGS P1s к Ньютону (1e-3, 1e-3): %.2e; строгий L-BFGS P2 к замкнутой форме: %.2e; боевой P1s к строгому: %.2e"
          % (np.max(np.abs(t1 - mine["n_P1s"])), np.max(np.abs(t2 - mine["q2"])), np.max(np.abs(ref["P1s"] - t1))))
    return bad


def compute():
    D, mo, rows = load()
    print("строк %d, месяцев %d, seeds нуля %d…%d, сигнала %d…%d" % (len(rows), len(mo), SEEDS_NULL[0], SEEDS_NULL[-1], SEEDS_SIG[0], SEEDS_SIG[-1]), flush=True)
    Lt, s1 = ladder(D, mo, rows)
    print("ladder: готово", flush=True)
    G, s2 = grid(D, mo, rows)
    return {"grid": G, "ladder": Lt, "seeds": pd.DataFrame(s1 + s2)}


def main(argv) -> int:
    if "--anchor" in argv:
        s0 = snapshot()
        bad = anchor()
        ro = snapshot() == s0
        print("только чтение: %s" % ro)
        print("anchor: ok" if not bad and ro else "anchor: FAIL %s" % bad)
        return 0 if not bad and ro else 1
    if "--write" in argv:
        if any(f.exists() for f in FILES.values()):
            raise SystemExit("CSV диагностики уже есть — повторная запись отказана")
        out = compute()
        for k, df in out.items():
            df.to_csv(FILES[k], index=False, float_format="%.15g")
        print("записаны: %s" % ", ".join(f.name for f in FILES.values()))
        return 0
    if "--check" in argv:
        s0 = snapshot()
        out, bad = compute(), []
        for k, df in out.items():
            old = pd.read_csv(FILES[k])
            num = df.select_dtypes("number").columns
            same = list(old.columns) == list(df.columns) and len(old) == len(df) and np.allclose(old[num].to_numpy(float), df[num].to_numpy(float), rtol=0, atol=1e-9, equal_nan=True)
            print("check: %s совпадает с пересчётом (≤ 1e-9): %s; строк %d" % (FILES[k].name, same, len(df)))
            bad += [] if same else [k]
        ro = snapshot() == s0
        print("только чтение: %s" % ro)
        print("check: ok" if not bad and ro else "check: FAIL %s" % bad)
        return 0 if not bad and ro else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
