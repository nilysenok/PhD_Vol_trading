"""IT_RAZBOR (Ж-298): сопоставление обновлений доверия с первым последующим выпуском и разности ожидаемой QLIKE.
Чистые функции (без чтения данных). F* — оракульная диагностика (условное среднее RV при известных параметрах генератора).
e(F) = r − ln r − 1, r = F*/F; ΔR₁ = e(F(p*)) − e(F(q)); ΔR₂ = e(F(π_next)) − e(F(p*))."""
from __future__ import annotations

import numpy as np
from scipy.special import expit


def proc_index(d, avail) -> np.ndarray:
    """Индекс дня обработки пары: первый i, у которого d[i] ≥ avail[j] (как `while avail[order[ptr]] <= d[i]` в проходе); n — не обработана."""
    return np.searchsorted(np.asarray(d), np.asarray(avail), side="left")


def next_issue(i_proc: int, k: int, s) -> int:
    """Первый выпуск i′ ≥ i_proc цепочки k (s[i′] = k): выпуск дня i_proc уже использует состояние после пар, закрытых к d[i_proc]. Нет — −1."""
    for i in range(i_proc, len(s)):
        if s[i] == k:
            return i
    return -1


def e_loss(Fstar, F):
    r = np.asarray(Fstar, float) / np.asarray(F, float)
    return r - np.log(r) - 1.0


def step_deltas(e_q, e_p, e_n) -> tuple:
    """(ΔR₁, ΔR₂): шаг 1 — p* против q, шаг 2 — π_next против p*."""
    return e_p - e_q, e_n - e_p


def formula_dr(mu, F_new, F_old):
    """Формула Ж-297: ΔR = μ(1/F_new − 1/F_old) + ln(F_new/F_old)."""
    return mu * (1.0 / F_new - 1.0 / F_old) + np.log(F_new / F_old)


def transitions(rec: dict, issue) -> dict:
    """rec: d, s, pi, Bt, Ct, kappa, on, Fstar (по датам); avail, n_it, u_q, p_star, pi_next (по парам; n_it ≥ 0 — обработана).
    issue(B, C, w, kappa, on) -> F (`wgt_core.issue(...)[1]`). Возвращает по сопоставленным переходам: j, k, i_proc, i′, q, p*, π_next, π(i′), F-веса, e, ΔR₁, ΔR₂; n_unmatched."""
    s, n = np.asarray(rec["s"]).astype(int), len(rec["d"])
    ip = proc_index(rec["d"], rec["avail"])
    done = np.flatnonzero(np.asarray(rec["n_it"]) >= 0)
    J, K, IP, IS = [], [], [], []
    unmatched = 0
    for j in done:
        k = int(s[j])
        i2 = next_issue(int(ip[j]), k, s) if ip[j] < n else -1
        if i2 < 0:
            unmatched += 1
            continue
        J.append(j), K.append(k), IP.append(int(ip[j])), IS.append(i2)
    J, K, IP, IS = (np.array(a, int) for a in (J, K, IP, IS))
    q = expit(np.asarray(rec["u_q"])[J])
    p, pn = np.asarray(rec["p_star"])[J], np.asarray(rec["pi_next"])[J]
    args = lambda w: (np.asarray(rec["Bt"])[IS], np.asarray(rec["Ct"])[IS], w, np.asarray(rec["kappa"])[IS], np.asarray(rec["on"])[IS])
    Fq, Fp, Fn = issue(*args(q)), issue(*args(p)), issue(*args(pn))
    mu = np.asarray(rec["Fstar"])[IS]
    eq, ep, en = e_loss(mu, Fq), e_loss(mu, Fp), e_loss(mu, Fn)
    d1, d2 = step_deltas(eq, ep, en)
    return dict(j=J, k=K, i_proc=IP, i_iss=IS, q=q, p=p, pn=pn, pi_iss=np.asarray(rec["pi"])[IS], Fq=Fq, Fp=Fp, Fn=Fn, mu=mu, dR1=d1, dR2=d2, n_unmatched=unmatched)
