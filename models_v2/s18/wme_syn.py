"""W12-ME, синтетические миры допуска (карточка `docs/otchety/harj_struct/W12/ME/CARD.md` разд. 7). Статус: DEVELOPMENT.
Реальные календарь, входы памяти (RV, J сессий ≤ d), K1, cfg8, C-K, выпущенные π, β и F⁰ = S-RCK; цель t⁺ — синтетическая, генерируется последовательно по дням независимо от будущих (ξ_t — свой для каждой пары),
реальная RV t⁺ не читается (`wme_data` читает таблицы без колонки rv). Все миры: Y = F_мира·exp(−σ²/2 + σξ), E[Y | информация d] = F_мира.
- `null(I, seed)` — B8 буквально: `wk_syn.null` над F⁰ = S-RCK (σ₀ = 0,5); добавочной информации нет.
- `mem(I, seed)` — положительный мир памяти: F_мира = F(θ*_mem) той же рекурсии (ln F = ln F_RCK + π·((1 − w)·Δh(θ*) + Δk)), θ*_mem = κ_mem·(форма), форма: убывающие веса недели a5 = (0,8; 0,4; 0; −0,4; −0,8),
  убывающие блоки месяца a22 = (0,6; 0,2; −0,2; −0,6), квартальная память c = (0,5; 0; −0,5) с δ_q = 0,15; прочие δ = 0. Эффект — в конечном F после всей рабочей рекурсии; оракул — F(θ*_mem) (информация дня d, без будущего).
- `har(I, seed)` — мир «верен обычный HAR-J с иными коэффициентами»: фильтры K1, δ_d = +0,10·κ_har, δ_w = −0,10·κ_har (больше веса дню, меньше неделе); оракул — F(θ*_har).
- `stress(I, seed)` — стресс: нулевой мир с тяжёлыми хвостами шума — σ = 1,25 с вероятностью 0,1, иначе 0,35 (Var ε ≈ 0,27 ≈ σ₀²), E[Y | d] = F⁰.
κ_mem, κ_har зафиксированы до первого прогона процедуры по выигрышу оракула ≈ 1 % QLIKE на нулевом шуме (без запуска процедуры; `oracle_gain`, разд. 7 CARD).
API: `S0`, `KAPPA_MEM`, `KAPPA_HAR`, `theta_mem()`, `theta_har()`, `lnf_world(I, th)`, `null`, `mem`, `har`, `stress`, `oracle(I, world)`, `oracle_gain(I, world, seeds)`."""
from __future__ import annotations

import numpy as np
import torch

from models_v2.s18 import wk_syn as KS
from models_v2.s18 import wme_model as M

S0 = KS.S0
KAPPA_MEM, KAPPA_HAR = 2.15, 2.4       # 17.11 до 16:54 по date (scratchpad w12/me/kappa.py), процедура не запускалась: выигрыш оракула на активных датах, seeds 74001…74020 — κ = 1/2/3: mem 0,27/0,87/1,90 %, har 0,24/0,72/1,45 %; степенная интерполяция до 1 %
P_HI, S_HI, S_LO = 0.1, 1.25, 0.35


def theta_mem() -> np.ndarray:
    th = np.zeros(M.NP)
    th[6] = 0.15
    th[M.I_A5] = (0.8, 0.4, 0.0, -0.4, -0.8)
    th[M.I_A22] = (0.6, 0.2, -0.2, -0.6)
    th[M.I_C] = (0.5, 0.0, -0.5)
    return KAPPA_MEM * th


def theta_har() -> np.ndarray:
    th = np.zeros(M.NP)
    th[1], th[2] = 0.10 * KAPPA_HAR, -0.10 * KAPPA_HAR
    return th


def lnf_world(I, th) -> np.ndarray:
    V = M.View(I, None, np.arange(len(I.d)))
    return M.lnf(torch.as_tensor(th), V, "ME1").numpy()


def _draw(F, seed: int) -> np.ndarray:
    xi = np.random.default_rng(seed).standard_normal(len(F))
    return F * np.exp(-0.5 * S0 ** 2 + S0 * xi)


def null(I, seed: int) -> np.ndarray:
    return KS.null({"F0": I.F0}, seed)


def mem(I, seed: int) -> np.ndarray:
    return _draw(np.exp(lnf_world(I, theta_mem())), seed)


def har(I, seed: int) -> np.ndarray:
    return _draw(np.exp(lnf_world(I, theta_har())), seed)


def stress(I, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    hi = rng.random(len(I.F0)) < P_HI
    s = np.where(hi, S_HI, S_LO)
    return I.F0 * np.exp(-0.5 * s ** 2 + s * rng.standard_normal(len(I.F0)))


WORLDS = {"null": null, "mem": mem, "har": har, "stress": stress}


def oracle(I, world: str) -> np.ndarray:
    if world == "mem":
        return np.exp(lnf_world(I, theta_mem()))
    if world == "har":
        return np.exp(lnf_world(I, theta_har()))
    return I.F0.copy()


def oracle_gain(I, world: str, seeds, act=None) -> dict:
    """Выигрыш оракула к F⁰ (без процедуры): 100·(1 − mean Q(orc)/mean Q(F⁰)) на датах act; sd(ln F_orc − ln F⁰)."""
    act = np.ones(len(I.F0), bool) if act is None else act
    o = oracle(I, world)
    q0, qo = [], []
    for s in seeds:
        Y = WORLDS[world](I, s)
        q0.append(KS.qlike(Y[act], I.F0[act]))
        qo.append(KS.qlike(Y[act], o[act]))
    return dict(gain_pct=100.0 * (1.0 - np.mean(qo) / np.mean(q0)), sd_ln=float(np.std(np.log(o[act] / I.F0[act]))))
