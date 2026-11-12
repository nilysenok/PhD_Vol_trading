"""S-B10-IMPL-2: протокол одного месяца Б10 (вынесено из `b10_walk`, ≤ 200 строк). Только расчёт.
"R" (`month_r`): сетка Λ = {0; 1e-1; 1e-2; 1e-3}, блоки 3 × 126, 2 из 3 (`r_walk.blocks` / `decide`), ω, c, m по T_b, G на уровне F обычной QLIKE; финал — подгонка на всём пуле P.
"SC" (`month_sc`): без R, λ ∈ {1e-4; 1e-3; 1e-2}, валидация 126 последних закрытых пар, |P| < 252 — 1e-2 (`rd_walk.choose_sc`).
vw(sel) — `b10_model.view` с собственным состоянием; результат — dict: active, lam, w, G, c, m, n_train, theta (6), C, b (2), om (2), spread, val, runs [(r, L, θ, b)]."""
from __future__ import annotations

import torch  # noqa: F401  (первым: потоки torch до lightgbm / xgboost, класс № 152)

import numpy as np

from models_v2.s18 import b10_layers as BL
from models_v2.s18 import b10_model as BM
from models_v2.s18 import cm_model as CM
from models_v2.s18 import cm_walk as CW
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as W

NAN, INF = float("nan"), float("inf")


def zero_res(P, c0m, active: bool, proto: str = "R") -> dict:
    return dict(active=active, lam=NAN, w=(NAN,) * 3, G=np.full((3, W.NB), NAN), c=INF if proto == "SC" else NAN, m=1.0 if proto == "SC" else NAN, n_train=len(P),
                theta=np.zeros(CM.NP), C=np.asarray(c0m, float).copy(), b=np.zeros(2), om=(NAN, NAN), spread=NAN, val=(NAN,) * 3, runs=[])


def lnf_of(V, kind: str, v) -> np.ndarray:
    """ln F на парах V (numpy, с веткой π̃ = π^base при b = 0 — как в выпуске); v — вектор вида (joint 8, pi 2)."""
    th, b = BM.split(np.asarray(v, float), kind)
    lnc = np.log(V.c0.numpy()) if th is None else np.log(V.c0.numpy() * CM.forward(torch.as_tensor(th), V, "CK")["M"].numpy())
    pi = BL.calib(V.l_pi.numpy(), V.s.numpy(), np.zeros(2) if b is None else b)
    return (1.0 - pi) * V.l_lnb.numpy() + pi * lnc + V.l_bg.numpy()


def zero_v(kind: str) -> np.ndarray:
    return np.zeros({"joint": CM.NP + 2, "pi": 2, "c": CM.NP}[kind])


def fit_set(V, kind: str, lam: float, mode: str) -> tuple:
    """Подгонка на множестве V (ω, c, m — только по его парам): (v, spread, runs, ω, c, m)."""
    om, c, m = BM.stats(V, kind, mode)
    v, sp, runs = BM.fit_full(V, kind, lam, c, m, mode, om)
    return v, sp, runs, om, c, m


def _gain(VT, VV, kind: str, lam: float, base: float) -> float:
    return float(RL.ell(VV.rv.numpy(), lnf_of(VV, kind, fit_set(VT, kind, lam, "R")[0])).mean()) - base


def _issue(out: dict, kind: str, v, sp, runs, vw, days, c0m) -> None:
    th, b = BM.split(np.asarray(v, float), kind)
    out.update(spread=sp, runs=runs, b=np.zeros(2) if b is None else b)
    if th is not None:
        out.update(theta=th, C=np.asarray(c0m, float) * CM.forward(torch.as_tensor(th), vw(days), "CK")["M"].numpy())


def month_r(kind: str, vw, P, days, c0m) -> dict:
    G = {lam: [] for lam in W.LAMS}
    for T, Vb in W.blocks(P):
        VT, VV = vw(T), vw(Vb)
        base = float(RL.ell(VV.rv.numpy(), lnf_of(VV, kind, zero_v(kind))).mean())
        for lam in W.LAMS:
            G[lam].append(_gain(VT, VV, kind, lam, base))
    lam, w = W.decide(G, "blocks")
    om, c, m = BM.stats(vw(P), kind, "R")
    out = zero_res(P, c0m, True)
    out.update(lam=lam, w=tuple(w[k] for k in W.LAMS), c=c, m=m, om=om)
    for i, k in enumerate(W.LAMS):
        out["G"][i, W.NB - len(G[k]):] = G[k]
    if lam > 0.0:
        v, sp, runs, _, _, _ = fit_set(vw(P), kind, lam, "R")
        _issue(out, kind, v, sp, runs, vw, days, c0m)
    return out


def sc_choose(vw, kind: str, P) -> tuple:
    if len(P) < CW.MIN_VALID:
        return CW.LAM_DEF, (NAN,) * 3
    Vt, Vv, best, val = vw(P[:-CW.VAL]), vw(P[-CW.VAL:]), None, []
    for lam in CM.LAMS:
        q = float(RL.ell(Vv.rv.numpy(), lnf_of(Vv, kind, fit_set(Vt, kind, lam, "plain")[0])).mean())
        val.append(q)
        if best is None or q <= best[0]:
            best = (q, lam)
    return best[1], tuple(val)


def month_sc(kind: str, vw, P, days, c0m) -> dict:
    lam, val = sc_choose(vw, kind, P)
    v, sp, runs, om, _, _ = fit_set(vw(P), kind, lam, "plain")
    out = zero_res(P, c0m, True, "SC")
    out.update(lam=lam, val=val, om=om)
    _issue(out, kind, v, sp, runs, vw, days, c0m)
    return out
