"""Помесячный проход варианта цикла 7 (K7-9; ARH7 разд. 5–6): ANC, LIN, GBM и их контроли и абляции поверх `common/proc_r.py` (`closed_pool`, `blocks`, `decide`).
Кадр подаёт вызывающий: `Rows` (ln F⁰, ℓ, блоки x, y, d, t⁺) и для GBMp `tree` (те же строки, сдвинутые входы деревьев); LINk, к2, абляции — иной набор или порядок
столбцов X, проход их не знает; ANC проход лишает X сам. Месяц с первым торговым днём D: пул — пары с t⁺ < D строго, включение — ≥ 252 закрытых дат (иначе ln A ≡ 0).
Блоки валидации — 3 последних по L_b = min(84, ⌊n/6⌋) дат t⁺; T_b — пары с t⁺ раньше min d блока (эмбарго h сессий), V_b ∉ T_b. Валидация — обычная QLIKE в
М17-свёртке на итоге F = F⁰·A (S по бумаге по T_b); точка допущена при выигрыше против θ = 0 минимум в 2 блоках из 3. Выбор — `PR.decide` (`r_walk.py:51-59`: больше блоков
с выигрышем, ничья — более сильное сжатие; ARH7 разд. 5 п. 6 пишет «средний выигрыш», но «действует реализация модуля»). GBM: сначала LIN на том же T_b, затем деревья
(50, 100, 200 или 0 = LIN), выигрыш деревьев — против LIN. c_T, m_T, κ — по бумаге; q = 0,99 — `proc_r_loss.Q`."""
from __future__ import annotations

import json
from dataclasses import dataclass
from types import SimpleNamespace as NS

import numpy as np

from models_v2.gl3v.common import proc_r as PR
from models_v2.gl3v.common.proc_r_loss import ell as QLIKE
from models_v2.gl3v.t4c7 import s_op as S
from models_v2.gl3v.t4c7.gbm import GRID as TREES, GbmDesign
from models_v2.gl3v.t4c7.lin import LinDesign, Rows, std_apply, ticker_cm

V, LEVEL_TOL, NAN3 = "proc_r/1", 1e-12, (float("nan"),) * 3


@dataclass(frozen=True)
class RSpec:
    v: str = V
    lams: tuple = (1e-1, 1e-2, 1e-3)    # от сильного сжатия к слабому
    trees: tuple = TREES
    n_blocks: int = 3
    block_max: int = 84
    rule_k: int = 2
    min_pool: int = 252
    embargo: int = 1                    # сессий = h

    def block_len(self, n_dates: int) -> int:
        return min(self.block_max, n_dates // 6)


@dataclass(frozen=True)
class Variant:
    name: str
    kind: str                           # anc | lin | gbm
    use_ell: bool = True                # False: w ≡ 0 (D1H)
    tree_cols: tuple | None = None      # столбцы X, видимые деревьям (None — все); GBM.nr — без r
    tree_ell: bool = True


@dataclass
class RFit:  # снимок месяца (в ряд); point: None ⇒ θ = 0; lin — λ; anc — 1,0; gbm — (λ | None, число деревьев)
    D: object
    point: object
    params: dict
    won: int
    gain_blocks: tuple
    c_T: dict
    m_T: dict
    kappa: dict
    n_dates: int
    n_pairs: int
    level_dev: float = 0.0
    active: bool = True
    v: str = V

    def row(self) -> dict:
        g = self.gain_blocks
        return dict(v=self.v, D=self.D, active=self.active, point=json.dumps(self.point), won=self.won, g1=g[0], g2=g[1], g3=g[2], level_dev=self.level_dev,
                    n_dates=self.n_dates, n_pairs=self.n_pairs, params=json.dumps(self.params))


class _Trees(GbmDesign):  # GBM с настраиваемым входом деревьев: столбцы X (GBM.nr — без r) и ℓ
    def __init__(self, lin, var):
        super().__init__(lin)
        self.cols, self.use_ell = var.tree_cols, var.tree_ell

    def _tree_x(self, gp, rows):
        x = std_apply(gp.std, rows.X, rows.tk)
        x = x if self.cols is None else x[:, list(self.cols)]
        return np.column_stack([rows.ell, x]) if self.use_ell else x


def m17(y, lnf, tk) -> float:
    q, tk = QLIKE(y, lnf), np.asarray(tk)
    return float(np.mean([q[tk == u].mean() for u in np.unique(tk)]))

def closed(tp, D) -> np.ndarray:
    """Закрытые пары: t⁺ < D строго («закрыто + 1» запрещено). `PR.closed_pool` берёт t⁺ ≤ x, поэтому x = D − 1 нс."""
    return PR.closed_pool(np.asarray(tp, "datetime64[ns]"), np.datetime64(D, "ns") - np.timedelta64(1, "ns"))

def blocks_of(d, tp, P, spec: RSpec) -> list:
    """[(T_b, V_b)]: V_b — `PR.blocks`, T_b — пары пула с t⁺ строго раньше первой даты d блока (эмбарго `spec.embargo` сессий)."""
    lb = spec.block_len(len(np.unique(tp[P])))
    cal = np.unique(np.concatenate([d[P], tp[P]]))
    out = []
    for _, Vb in PR.blocks(tp, P, spec.n_blocks, lb):
        i = int(np.searchsorted(cal, tp[Vb].min())) - spec.embargo
        if i < 0:
            raise ValueError("blocks_of: эмбарго длиннее истории пула")
        out.append((P[tp[P] < cal[i]], Vb))
    return out

def _h(des, par, rows, tree):
    return des.h(par, rows, tree) if isinstance(des, GbmDesign) else des.h(par, rows)

def _ln_a(des, par, rT, rR, tT=None, tR=None):
    """ln A на строках R: S по бумаге, границы и нормировка по h на T — один применённый путь. -> (ln A, h_T, границы)."""
    hT = _h(des, par, rT, tT)
    sb = S.fit_s(hT, rT.tk)
    return S.apply_s(sb, _h(des, par, rR, tR), rR.tk), hT, sb

def _sub(tree, idx):
    return None if tree is None else tree.take(idx)

def _qv(rV, lna=0.0) -> float:
    return m17(rV.y, rV.base_ln + lna, rV.tk)

def _select_lin(rows, bl, lin, keys, lam_of, spec):
    G, fits = {k: [] for k in keys}, {}
    for b, (T, Vb) in enumerate(bl):
        rT, rV = rows.take(T), rows.take(Vb)
        for k in keys:
            fits[b, k] = lin.fit(rT, lam_of(k))
            G[k].append(_qv(rV, _ln_a(lin, fits[b, k], rT, rV)[0]) - _qv(rV))
    key, w = PR.decide(G, "blocks", spec.rule_k, tuple(keys))
    return key, w, G, fits


def _select_trees(rows, bl, fits, lkey, lin, gbm, spec, tree):
    keys = tuple(1.0 / n for n in spec.trees)           # больший ключ — меньше деревьев — более сильное сжатие
    G = {k: [] for k in keys}
    for b, (T, Vb) in enumerate(bl):
        rT, rV, tT, tV = rows.take(T), rows.take(Vb), _sub(tree, T), _sub(tree, Vb)
        lp = fits[b, lkey] if lkey else lin.zero(rows.X.shape[1])
        ref = _qv(rV, _ln_a(lin, lp, rT, rV)[0])
        for n, k in zip(spec.trees, keys):
            G[k].append(_qv(rV, _ln_a(gbm, gbm.fit(rT, n, lp, tT), rT, rV, tT, tV)[0]) - ref)
    key, w = PR.decide(G, "blocks", spec.rule_k, keys)
    return {k: n for n, k in zip(spec.trees, keys)}.get(key, 0), (w[key] if key else 0), (tuple(G[key]) if key else NAN3)


def _choose(rows, P, var, spec, tree) -> NS:
    if var.kind not in ("anc", "lin", "gbm"):
        raise ValueError(f"Variant.kind {var.kind!r}")
    lin = LinDesign(var.use_ell)
    keys, lam_of = ((1.0,), (lambda _: 0.0)) if var.kind == "anc" else (spec.lams, (lambda x: x))
    bl = blocks_of(rows.d, rows.tp, P, spec)
    key, w, G, fits = _select_lin(rows, bl, lin, keys, lam_of, spec)
    rP = rows.take(P)
    lpar = lin.fit(rP, lam_of(key)) if key else lin.zero(rows.X.shape[1])
    won, gains = (w[key], tuple(G[key])) if key else (0, NAN3)
    if var.kind != "gbm":
        return NS(des=lin, par=lpar, tP=None, point=key or None, won=won, gains=gains, lam=key, trees=0)
    gbm = _Trees(lin, var)
    n, tw, tg = _select_trees(rows, bl, fits, key, lin, gbm, spec, tree)
    point = (key or None, n) if (key or n) else None
    if n == 0:
        return NS(des=lin, par=lpar, tP=None, point=point, won=won, gains=gains, lam=key, trees=0)
    return NS(des=gbm, par=gbm.fit(rP, n, lpar, _sub(tree, P)), tP=_sub(tree, P), point=point, won=tw, gains=tg, lam=key, trees=n)


def fit_month(rows: Rows, D, days, var: Variant, spec: RSpec = RSpec(), tree: Rows | None = None) -> tuple:
    """Одна переоценка в первый торговый день D. -> (ln A на строках days, RFit). Пул < min_pool дат — ln A ≡ 0, active = False."""
    D = np.datetime64(D, "ns")
    P = closed(rows.tp, D)
    nd = len(np.unique(rows.d[P]))
    if nd < spec.min_pool:
        return np.zeros(len(days)), RFit(D, None, {}, 0, NAN3, {}, {}, {}, nd, len(P), active=False)
    sel, rP = _choose(rows, P, var, spec, tree), rows.take(P)
    cm, lp = ticker_cm(rP), (sel.par.lin if sel.trees else sel.par)
    c, m = {u: v[0] for u, v in cm.items()}, {u: v[1] for u, v in cm.items()}
    snap = dict(D=D, point=sel.point, won=sel.won, gain_blocks=sel.gains, c_T=c, m_T=m, kappa={u: c[u] / m[u] for u in c}, n_dates=nd, n_pairs=len(P),
                params=dict(w=float(lp.w), lam=sel.lam or None, trees=sel.trees, theta=[float(t) for t in lp.theta], ok=bool(lp.ok)))
    if sel.point is None:
        return np.zeros(len(days)), RFit(**snap)
    a, hT, sb = _ln_a(sel.des, sel.par, rP, rows.take(days), sel.tP, _sub(tree, days))
    lev = S.level_dev(sb, hT, rP.tk)
    if not lev <= LEVEL_TOL:
        raise RuntimeError(f"fit_month: mean_T A ≠ 1 на применённом множителе, отклонение {lev:.3e} (D = {D})")
    return a, RFit(level_dev=lev, **snap)


def refit_dates(d) -> np.ndarray:
    """Первый торговый день каждого календарного месяца по датам кадра."""
    u = np.unique(np.asarray(d, "datetime64[ns]"))
    ym = u.astype("datetime64[M]")
    return u[np.r_[True, ym[1:] != ym[:-1]]]


def walk(rows: Rows, var: Variant, spec: RSpec = RSpec(), tree: Rows | None = None, refit=None) -> tuple:
    """Помесячный проход. -> (ln A на всех строках кадра, [RFit]); строки до первого активного месяца — 0."""
    d = np.asarray(rows.d, "datetime64[ns]")
    rows = Rows(rows.tk, rows.ell, rows.X[:, :0] if var.kind == "anc" else rows.X, rows.base_ln, rows.y, d, np.asarray(rows.tp, "datetime64[ns]"))
    refit = refit_dates(d) if refit is None else np.asarray(refit, "datetime64[ns]")
    ends = list(refit[1:]) + [d.max() + np.timedelta64(1, "D")]
    lna, snaps = np.zeros(len(d)), []
    for D, E in zip(refit, ends):
        days = np.flatnonzero((d >= D) & (d < E))
        lna[days], snap = fit_month(rows, D, days, var, spec, tree)
        snaps.append(snap)
    return lna, snaps
