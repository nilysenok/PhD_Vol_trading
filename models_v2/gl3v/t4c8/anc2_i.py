"""Р6-K8A, K8-1: вариант со сжатием отклонений веса по бумаге (HHi; ARH8 3.1, карточка h1 разд. 3, слот S2).

ln F = ln core + S_i(a_i + (w + δ_i)·ℓ), штраф λ·Σδ_i² (a_i и w без штрафа). Сетка R: λ ∈ {10; 1; 0,1} и θ = 0; θ = 0 ⇔ δ ≡ 0, то есть строка = выход родителя:
- `ref="s1"`: родитель — якорь S1 (`anc2.anchor_walk`; в месяцах, где у S1 θ = 0, родитель — core). Эталон блока валидации — S1, обученный на том же T_b (или A ≡ 1, если у S1 в месяце θ = 0);
- `ref="half"`: родитель — равный пул без параметров (S1′), w = ½ зафиксирован; нужен `pool_ln` = ½ ln a + ½ ln b по строкам; эталон блока — пул (без S, без R).
Правило, пул (t⁺ < D строго), блоки, эмбарго и включение с 252 закрытых дат — как у `t4c7.walk` (`closed`, `blocks_of`, `PR.decide`: ничья — большее λ, то есть сильнее сжатие).
Если ни одно λ не выиграло в 2 блоках из 3, выход месяца — родитель побитно (тот же вызов `t4c7.walk.fit_month` / `pool`). S применяется к применённому множителю (`S.level_dev`)."""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.common import proc_r as PR
from models_v2.gl3v.t4c7 import s_op as S, walk as W
from models_v2.gl3v.t4c7.lin import Rows, ticker_cm
from models_v2.gl3v.t4c8.anc2 import VARIANT, AnchorDesign

LAMS = (10.0, 1.0, 0.1)    # от сильного сжатия к слабому; ключ-большее λ — сильнее сжатие
NAN3 = W.NAN3


def _ln_a(des, par, rT, rR):
    hT = des.h(par, rT)
    sb = S.fit_s(hT, rT.tk)
    return S.apply_s(sb, des.h(par, rR), rR.tk), hT, sb


def _qv(rV, lna=0.0) -> float:
    return W.m17(rV.y, rV.base_ln + lna, rV.tk)


def _gain(rows, bl, mode, lams, des_i, des_1):
    """G[λ][b] = M17_V(HHi_λ на T_b) − M17_V(эталон на T_b); эталон: mode 's1' — S1 на том же T_b, 'zero' — A ≡ 1 (у S1 в месяце θ = 0), 'half' — пул ½ℓ."""
    G = {lam: [] for lam in lams}
    for T, Vb in bl:
        rT, rV = rows.take(T), rows.take(Vb)
        q0 = {"half": lambda: _qv(rV, 0.5 * rV.ell), "zero": lambda: _qv(rV),
              "s1": lambda: _qv(rV, _ln_a(des_1, des_1.fit(rT, 0.0), rT, rV)[0])}[mode]()
        for lam in lams:
            G[lam].append(_qv(rV, _ln_a(des_i, des_i.fit(rT, lam), rT, rV)[0]) - q0)
    return G


def fit_month(rows: Rows, D, days, ref: str = "s1", pool_ln=None, spec: W.RSpec = W.RSpec(), lams: tuple = LAMS) -> tuple:
    """Одна переоценка в первый торговый день D. -> (ln F на строках days, RFit). Пул < min_pool дат — ln F = родитель, active = False."""
    if ref not in ("s1", "half") or (ref == "half" and pool_ln is None):
        raise ValueError("ref: 's1' или 'half' (с pool_ln)")
    D = np.datetime64(D, "ns")
    parent_s1 = None
    if ref == "s1":
        lna1, parent_s1 = W.fit_month(rows, D, days, VARIANT, spec)
        parent = rows.base_ln[days] + lna1
    else:
        parent = np.asarray(pool_ln, float)[days]
    P = W.closed(rows.tp, D)
    nd = len(np.unique(rows.d[P]))
    if nd < spec.min_pool:
        return parent, W.RFit(D, None, {}, 0, NAN3, {}, {}, {}, nd, len(P), active=False)
    des_i = AnchorDesign(delta=True, w_fixed=0.5 if ref == "half" else None)
    des_1 = AnchorDesign()
    mode = "half" if ref == "half" else ("zero" if parent_s1.point is None else "s1")
    bl = W.blocks_of(rows.d, rows.tp, P, spec)
    G = _gain(rows, bl, mode, lams, des_i, des_1)
    key, w = PR.decide(G, "blocks", spec.rule_k, tuple(lams))
    rP = rows.take(P)
    cm = ticker_cm(rP)
    c, m = {u: v[0] for u, v in cm.items()}, {u: v[1] for u, v in cm.items()}
    snap = dict(D=D, point=key or None, won=w[key] if key else 0, gain_blocks=tuple(G[key]) if key else NAN3, c_T=c, m_T=m,
                kappa={u: c[u] / m[u] for u in c}, n_dates=nd, n_pairs=len(P))
    if not key:
        return parent, W.RFit(params=dict(lam=None, parent=ref), **snap)
    par = des_i.fit(rP, key)
    a, hT, sb = _ln_a(des_i, par, rP, rows.take(days))
    lev = S.level_dev(sb, hT, rP.tk)
    if not lev <= W.LEVEL_TOL:
        raise RuntimeError(f"fit_month (HHi): mean_T A ≠ 1 на применённом множителе, отклонение {lev:.3e} (D = {D})")
    prm = dict(lam=key, w=float(par.w), delta=[float(x) for x in par.delta], parent=ref)
    return rows.base_ln[days] + a, W.RFit(level_dev=lev, params=prm, **snap)


def walk(rows: Rows, ref: str = "s1", pool_ln=None, spec: W.RSpec = W.RSpec(), lams: tuple = LAMS, refit=None) -> tuple:
    """Помесячный проход HHi. -> (ln F на всех строках, [RFit]). Строки до первой переоценки — родитель."""
    d = np.asarray(rows.d, "datetime64[ns]")
    rows = Rows(rows.tk, rows.ell, rows.X[:, :0], rows.base_ln, rows.y, d, np.asarray(rows.tp, "datetime64[ns]"))
    refit = W.refit_dates(d) if refit is None else np.asarray(refit, "datetime64[ns]")
    ends = list(refit[1:]) + [d.max() + np.timedelta64(1, "D")]
    parent0 = rows.base_ln if ref == "s1" else np.asarray(pool_ln, float)
    lnf, snaps = parent0.copy(), []
    for D, E in zip(refit, ends):
        days = np.flatnonzero((d >= D) & (d < E))
        lnf[days], snap = fit_month(rows, D, days, ref, pool_ln, spec, lams)
        snaps.append(snap)
    return lnf, snaps
