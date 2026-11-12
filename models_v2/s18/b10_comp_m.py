"""S-B10-EVAL-2 (Ж-260; `S_B10_SPEC.md`, разд. 6, 10.6): чистые меры разложения ln F и правило COMP — без чтения файлов. Только расчёт.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD; гипотеза выбрана после просмотра S-R, S-L, S-Z, S-RCD; не OOS.
Публичное API:
- `TH` — пороги правила COMP (разд. 6.3), единственное место констант; `COMP_TEXT`;
- `parts(lnB, S, R) -> dict` — Δ_t = P_t + K_t + Bt_t (разд. 6.1; S, R — dict с pi, pib, lnC, bg, F); невязка `resid`;
- `rho_pk(P, K, act, mon)`, `r_c(P, K, act)` — меры только на активных датах (разд. 6.2);
- `q_parts(rv, lnB, S, R, act)` — вклад частей в QLIKE и взаимодействие I_Q;
- `verdict(v) -> (код 1…4, текст)` — правило COMP, значения v: share_b, share_theta, rho_pk, r_c, rerun_share, div_share, sign_hold_0, sign_hold_1."""
from __future__ import annotations

import numpy as np

from models_v2.s11.v4_ntp_state import qlike

TH = dict(share_min=0.2, eps_b=0.005, eps_theta=0.005, rho=-0.5, rc=0.5, dlnf=0.01, rerun_share=0.05, b_div=0.5, div_months=1.0 / 3.0, sign=0.6, l_tol=1e-8)
COMP_TEXT = {1: "не обучается", 2: "π и C компенсируют друг друга", 3: "параметры неустойчивы", 4: "π и C обучаются, изменение F устойчиво"}


def parts(lnB, S: dict, R: dict) -> dict:
    """Точное билинейное разложение ln F_S − ln F_R (разд. 6.1): P — часть π, K — часть C, Bt — календарная поправка; Pr + Pb = P."""
    mid = 0.5 * (S["lnC"] + R["lnC"]) - lnB
    P, K, Bt = (S["pi"] - R["pi"]) * mid, 0.5 * (S["pi"] + R["pi"]) * (S["lnC"] - R["lnC"]), S["bg"] - R["bg"]
    delta = np.log(S["F"]) - np.log(R["F"])
    return dict(P=P, K=K, Bt=Bt, Pr=(S["pib"] - R["pi"]) * mid, Pb=(S["pi"] - S["pib"]) * mid, delta=delta, resid=delta - (P + K + Bt))


def _corr(a, b) -> float:
    return float("nan") if len(a) < 3 or np.std(a) == 0.0 or np.std(b) == 0.0 else float(np.corrcoef(a, b)[0, 1])


def rho_pk(P, K, act, mon) -> tuple:
    """(ρ_PK по активным датам, ρ по помесячным суммам P_m, K_m активных месяцев)."""
    a, m = np.asarray(act, bool), np.asarray(mon)[np.asarray(act, bool)]
    P, K = np.asarray(P)[a], np.asarray(K)[a]
    ms = np.unique(m)
    return _corr(P, K), _corr(np.array([P[m == k].sum() for k in ms]), np.array([K[m == k].sum() for k in ms]))


def r_c(P, K, act) -> float:
    """R_c = 1 − Σ|P + K| / Σ(|P| + |K|) на активных датах; суммы по модулям (не со знаком)."""
    a = np.asarray(act, bool)
    den = float(np.abs(np.asarray(P)[a]).sum() + np.abs(np.asarray(K)[a]).sum())
    return float("nan") if den == 0.0 else 1.0 - float(np.abs(np.asarray(P)[a] + np.asarray(K)[a]).sum()) / den


def q_parts(rv, lnB, S: dict, R: dict, act) -> dict:
    """Δ_Q (% QLIKE ряда R) на активных датах для F^P (π̃ при C_R), F^K (C при π_R), F^{P+K} (оба), все с β ряда S; I_Q = Δ_Q(P+K) − Δ_Q(P) − Δ_Q(K)."""
    a, rv = np.asarray(act, bool), np.asarray(rv, float)
    q = lambda lnf: float(qlike(rv[a], np.exp(lnf)[a]).mean())
    q0 = q(np.log(R["F"]))
    lf = lambda pi, lc: (1.0 - pi) * lnB + pi * lc + S["bg"]
    d = {k: 100.0 * (q(lf(pi, lc)) - q0) / q0 for k, (pi, lc) in dict(P=(S["pi"], R["lnC"]), K=(R["pi"], S["lnC"]), PK=(S["pi"], S["lnC"])).items()}
    return dict(Q_ref=q0, Q_S=q(np.log(S["F"])), dQ_S=100.0 * (q(np.log(S["F"])) - q0) / q0, dQ_P=d["P"], dQ_K=d["K"], dQ_PK=d["PK"], I_Q=d["PK"] - d["P"] - d["K"])


def verdict(v: dict) -> tuple:
    """Правило COMP (разд. 6.3), по порядку, первое выполненное; пороги — `TH`. Пропущенное значение (nan) условия не выполняет."""
    f = lambda c: bool(c)
    nb, nt = f(v["share_b"] < TH["share_min"]), f(v["share_theta"] < TH["share_min"])
    if nb or nt:
        return 1, "; ".join(n + " не обучается" for n, z in (("π", nb), ("C", nt)) if z)
    if f(v["rho_pk"] <= TH["rho"]) and f(v["r_c"] >= TH["rc"]):
        return 2, COMP_TEXT[2]
    why = [n for n, z in (("а", v["rerun_share"] > TH["rerun_share"]), ("б", v["div_share"] >= TH["div_months"]), ("в", v["sign_hold_0"] < TH["sign"] and v["sign_hold_1"] < TH["sign"])) if f(z)]
    if why:
        return 3, COMP_TEXT[3] + " (условия: " + ", ".join(why) + ")"
    return 4, COMP_TEXT[4]
