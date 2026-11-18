"""W13-GT, синтетические миры допуска (карточка `docs/otchety/harj_struct/GT/CARD.md` разд. 8; seeds — `SEEDS.md`). Статус: DEVELOPMENT.
Входы — реальные d, t⁺, B, s, C_R, gap (`wgt_core.inputs_syn`, колонка rv НЕ читается); цель Y — синтетическая: Y = F*·Z, Z = exp(σ₀ξ − σ₀²/2), σ₀ = 0,5. Эксперты B̃ = B, C̃ = B·(C/B)^k (k = 1 — C̃ = C веткой, побитно).
Рабочий путь — только по собственному прошлому синтетики: контроль = `E1.run` над (Y, B̃, C̃, s) + `x1_w5_gap.walk` (κ^syn); GT — над теми же B̃, C̃, κ^syn с η, α контроля.
Миры: «a» (π* = (0,75; 0,30), β* = 0,10), «c» (смена на позиции 1099 к π* = (0,25; 0,70)), «g_cal»/«g_stress» (как «a» с шумом `iv_syn.noise`), «g_inj» (как «a», Z трёх дат ×10⁸, ×10⁻⁸, ×10⁴), «b» (нулевой: F*_d = F^ctrl_d, Y_d порождается ПОСЛЕ выпуска F^ctrl_d — `gen_null_b`, онлайн).
Меры: e(F) = mean(r − ln r − 1), r = F*/F; F^½ (π ≡ ½), F^or (π ≡ π*), F^pure (π ∈ {0; 1} по цепочкам, лучшая из 4 комбинаций по ē); share(X) = (ē(F^½) − ē(F^X))/(ē(F^½) − ē(F^or)); c = 100·(Q(Y, F^GT)/Q(Y, F^ctrl) − 1).
API: `experts`, `ctrl`, `gen_null_b`, `make`, `repeat`, `summarize`, `pure_best`."""
from __future__ import annotations

import bisect

import numpy as np
import pandas as pd
from scipy.special import expit

from models_v2.s11.v4_ntp_state import combine, qlike
from models_v2.s15 import de_e1_state as E1
from models_v2.s16 import x1_w5_gap as W5
from models_v2.s16 import x1_z_walk as ZW
from models_v2.s16.x1_ya_walk import ACTIVATION, month_starts
from models_v2.s18 import iv_syn as IV
from models_v2.s18 import wgt_core as K

S0, BETA_STAR, PI_A, PI_C, SWITCH = 0.5, 0.10, (0.75, 0.30), (0.25, 0.70), 1099
INJ = (1e8, 1e-8, 1e4)
PURE = ((0, 0), (0, 1), (1, 0), (1, 1))


def experts(B, C, k: int) -> tuple:
    B, C = np.asarray(B, float), np.asarray(C, float)
    return B, (C if k == 1 else B * (C / B) ** k)


def pi_star(world: str, s) -> np.ndarray:
    s = np.asarray(s).astype(int)
    pi = np.where(s == 0, PI_A[0], PI_A[1])
    if world == "c":
        late = np.where(s == 0, PI_C[0], PI_C[1])
        pi = np.where(np.arange(len(s)) >= SWITCH, late, pi)
    return pi


def truth_f(Bt, Ct, s, gap, world: str):
    """F*_d = combine(B̃, C̃, π*_{s_d})·e^{β*·gap_d} (миры a, c, g_*)."""
    return combine(Bt, Ct, pi_star(world, s)) * np.exp(BETA_STAR * np.asarray(gap, float))


def draw_z(rng, n: int, kind: str = "main") -> np.ndarray:
    if kind == "main":
        return np.exp(S0 * rng.standard_normal(n) - 0.5 * S0 ** 2)
    return IV.noise(rng, n, kind)


def ctrl(Y, Bt, Ct, s, d, tp, gap) -> dict:
    """Контроль синтетики: X1 (`E1.run`) и поправка перерыва (`W5.walk`); κ^syn = β·1[on]."""
    c = E1.run(Y, Bt, Ct, s, d, tp)
    w = W5.walk(d, tp, Y, c["F"], gap)
    on = (np.asarray(gap) == 1) & ~w["refit_date"].isna().to_numpy()
    beta = w["beta"].to_numpy()
    return dict(c, X1=c["F"], F=w["F"].to_numpy(), beta=beta, on=on, kappa=np.where(on, beta, 0.0))


def _ql(y, f) -> float:
    return float(qlike(np.array([y]), np.array([f]))[0])


def gen_null_b(B, C, s, d, tp, gap, Z) -> dict:
    """Нулевой мир (б), онлайн: в день i — пары t⁺ ≤ d_i, η, α (помесячно по `E1.select_alpha`), три контрфактические цепочки α, основная цепочка, X1_i, β W5 (первый день месяца ≥ 2018-07-02,
    пул t⁺ ≤ D), F^ctrl_i; ПОСЛЕ этого Y_i = F^ctrl_i·Z_i. Те же формулы и порядок, что `E1.run` и `W5.walk` — сверка побитно в `wgt_chk --pre syn`."""
    n, G = len(d), E1.GRID
    B, C, s, d, gap = np.asarray(B, float), np.asarray(C, float), np.asarray(s).astype(int), np.asarray(d), np.asarray(gap)
    avail = np.asarray(E1.closed_date(np.asarray(tp), d))
    order, ptr, pool = np.argsort(avail, kind="stable"), 0, []
    Y, qc, qm, pi, X1, Fs, bt = (np.full(n, np.nan) for _ in range(7))
    a_all, eta_a = np.empty((n, 2)), np.full(n, np.nan)
    loss, lgc, lg = {a: np.full(n, np.nan) for a in G}, {a: [0.0, 0.0] for a in G}, [0.0, 0.0]
    starts, cur, month, bcur, eta = set(month_starts(d)), [E1.A_DEF] * 2, None, None, np.nan
    for i in range(n):
        new = []
        while ptr < n and avail[order[ptr]] <= d[i]:
            new.append(order[ptr])
            ptr += 1
        for j in new:
            bisect.insort(pool, qc[j])
            bisect.insort(pool, qm[j])
        if pool:
            eta = 1.0 / max(0.5 * (pool[len(pool) // 2] + pool[(len(pool) - 1) // 2]), E1.EPS)
        t = pd.Timestamp(d[i])
        if (t.year, t.month) != month:
            month = (t.year, t.month)
            cur = [E1.select_alpha(loss, s, avail, d, i, k) for k in (0, 1)]
        a_all[i], eta_a[i] = cur, eta
        e = eta if np.isfinite(eta) else 0.0
        for j in new:
            k = int(s[j])
            for a in G:
                lgc[a][k] -= e * (qc[j] - qm[j])
                lgc[a][k] = float(E1.logit((1.0 - a) * expit(lgc[a][k]) + a / 2.0))
            lg[k] -= e * (qc[j] - qm[j])
            lg[k] = float(E1.logit((1.0 - cur[k]) * expit(lg[k]) + cur[k] / 2.0))
        pi[i] = expit(lg)[s[i]]
        X1[i] = combine(B[i:i + 1], C[i:i + 1], pi[i:i + 1])[0]
        if i in starts:
            bcur = None
            if t >= ACTIVATION:
                ix = ZW.closed_pool(tp, d, d[i])
                bcur = W5.beta_gap(np.log(Y[ix] / X1[ix]), gap[ix])
        bt[i] = 0.0 if bcur is None else bcur
        Fs[i] = X1[i] * np.exp(np.array([bcur]))[0] if (gap[i] == 1 and bcur is not None) else X1[i]
        Y[i] = Fs[i] * Z[i]
        qc[i], qm[i] = _ql(Y[i], C[i]), _ql(Y[i], B[i])
        for a in G:
            loss[a][i] = _ql(Y[i], combine(B[i:i + 1], C[i:i + 1], np.array([expit(lgc[a])[s[i]]]))[0])
    return dict(Y=Y, Fstar=Fs, pi=pi, X1=X1, a0=a_all[:, 0], a1=a_all[:, 1], eta=eta_a, beta=bt)


def make(world: str, inp: dict, k: int, seed: int) -> dict:
    """Один мир: Y, F*, эксперты. Генератор — `np.random.default_rng(seed)`, один вызов шума на повтор."""
    Bt, Ct = experts(inp["B"], inp["C"], k)
    n, rng = len(Bt), np.random.default_rng(seed)
    Z = draw_z(rng, n, {"g_cal": "cal", "g_stress": "stress"}.get(world, "main"))
    if world == "g_inj":
        Z = Z.copy()
        Z[rng.choice(n, 3, replace=False)] *= np.array(INJ)
    if world == "b":
        g = gen_null_b(Bt, Ct, inp["s"], inp["d"], inp["tp"], inp["gap"], Z)
        return dict(Bt=Bt, Ct=Ct, Y=g["Y"], Fstar=g["Fstar"], Z=Z, online=g)
    Fs = truth_f(Bt, Ct, inp["s"], inp["gap"], "c" if world == "c" else "a")
    return dict(Bt=Bt, Ct=Ct, Y=Fs * Z, Fstar=Fs, Z=Z)


def _e(Fs, F) -> float:
    r = np.asarray(Fs) / np.asarray(F)
    return float(np.mean(r - np.log(r) - 1.0))


def _q(Y, F) -> float:
    return float(np.mean(qlike(Y, F)))


def repeat(inp: dict, k: int, world: str, seed: int, run_gt: bool = True) -> dict:
    """Один повтор: e и Q по всем 2198 датам для F^½, F^or, четырёх чистых, контроля и GT (при run_gt); конечность, диапазон π, доля шагов |Δ logit| > 5."""
    m = make(world, inp, k, seed)
    Y, Bt, Ct, Fs, s = m["Y"], m["Bt"], m["Ct"], m["Fstar"], inp["s"]
    c = ctrl(Y, Bt, Ct, s, inp["d"], inp["tp"], inp["gap"])
    iss = lambda pi: K.issue(Bt, Ct, pi, c["kappa"], c["on"])[1]
    ps = pi_star(world, s)
    V = {"half": iss(np.full(len(Y), 0.5)), "or": iss(ps), "ctrl": c["F"]}
    V.update({"p%d%d" % ab: iss(np.where(np.asarray(s) == 0, float(ab[0]), float(ab[1]))) for ab in PURE})
    out = dict(seed=seed, world=world, k=k, finite=True, pi_lo=1.0, pi_hi=0.0, big=0.0)
    if run_gt:
        o = K.pass_(Y, Bt, Ct, s, inp["d"], inp["tp"], c["kappa"], c["on"], c["eta"], c["a0"], c["a1"], "g")
        V["gt"] = o["F"]
        ok = bool(np.isfinite(o["F"]).all() and (o["F"] > 0).all() and np.isfinite(o["pi0"]).all() and np.isfinite(o["pi1"]).all())
        lo, hi = float(min(o["pi0"].min(), o["pi1"].min())), float(max(o["pi0"].max(), o["pi1"].max()))
        out.update(finite=ok and lo >= 0.005 - 1e-12 and hi <= 0.995 + 1e-12, pi_lo=lo, pi_hi=hi, big=float(o["nbig"].sum() / len(Y)), n_diff=int((o["pi"] != c["pi"]).sum()),
                   dpi=float(np.mean(np.abs(o["pi"] - ps))), dpi_ctrl=float(np.mean(np.abs(c["pi"] - ps))))
    if world == "c":
        out["eh"] = {n: (_e(Fs[:SWITCH], F[:SWITCH]), _e(Fs[SWITCH:], F[SWITCH:])) for n, F in V.items()}
    out["e"] = {n: _e(Fs, F) for n, F in V.items()}
    out["q"] = {n: _q(Y, F) for n, F in V.items()}
    out["q_or"] = float(np.mean(qlike(m["Z"], np.ones(len(Y)))))
    out["c"] = 100.0 * (out["q"]["gt"] / out["q"]["ctrl"] - 1.0) if run_gt else float("nan")
    return out


def pure_best(es: dict) -> tuple:
    """(имя, ē) лучшей из четырёх чистых комбинаций по средним ē повторов."""
    return min(((n, v) for n, v in es.items() if n.startswith("p") and n[1:].isdigit()), key=lambda t: t[1])


def summarize(reps: list, key: str = "e") -> dict:
    """Средние по повторам и доли доступного эффекта; key = "e" (ожидаемая) или "q" (реализованная)."""
    mean = {n: float(np.mean([r[key][n] for r in reps])) for n in reps[0][key]}
    pn, pv = pure_best(mean)
    den = mean["half"] - mean["or"]
    sh = lambda v: (mean["half"] - v) / den if den != 0 else float("nan")
    out = dict(mean=mean, pure=pn, share_pure=sh(pv), share_ctrl=sh(mean["ctrl"]), n=len(reps))
    if "gt" in mean:
        out.update(share_gt=sh(mean["gt"]), pure_e=pv)
    return out
