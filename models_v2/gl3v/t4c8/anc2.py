"""Р6-K8A, K8-1: «якорь между рядами» для процедуры R (ARH8 3.1, 4.1; карточки C8 h1, h5, h22).

ln F = ln core + S_i(a_i + w·ℓ). `core` и ℓ — аргументы (не зашиты): HH — core = ln B0, ℓ = ln LIN − ln B0; ANC-L — core = ln F⁰, ℓ = ln L − ln F⁰;
P22 — core = ln L, ℓ = ln M − ln L. a_i — свободные члены бумаг без штрафа; w ∈ [0, 1] общий; сетка R = {θ = 0; w свободен} (точка θ = 0 — ln A ≡ 0, F = core побитно).
Проход — `t4c7.walk.walk` для варианта `anc` (X пуст): тот же пул t⁺ < D, блоки, эмбарго из данных, включение с 252 закрытых дат и оператор S по бумаге на применённом множителе
(`s_op.apply_s`, класс № 205); здесь — только сборка `Rows` и сложение с core. Вариант со сжатием по бумаге (HHi) — `anc2_i.py`.
Пулы без параметров: `pool(a, b)` = ½ ln a + ½ ln b, без S и R (HH½, HHk½, P5½, M22).
Плацебо — `shifted`: значение той же бумаги на 252 сессии раньше без переноса (не `np.roll`, не 251); первые 252 сессии бумаги — `fill` (поправка A = 1 ⇒ 0; канал — запасное значение).
Совместимость с `common/proc_r`: `to_panel`/`cfg` дают панель и Cfg для `PR.fit_month`/`PR.walk` с теми же столбцами; `common` не правится."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from models_v2.gl3v.common import proc_r as PR
from models_v2.gl3v.t4c7 import walk as W
from models_v2.gl3v.t4c7.lin import Rows, loss_grad, row_stats, ticker_cm

SHIFT = 252
VARIANT = W.Variant("anc", "anc")


def ell_of(core, other) -> np.ndarray:
    """ℓ = ln other − ln core (оба — ln-ряды одного ключа)."""
    return np.asarray(other, float) - np.asarray(core, float)


def anchor_rows(tk, d, tp, y, core, ell) -> Rows:
    """`Rows` для якоря: ln F⁰ слота = core, ℓ, блоков x нет (n × 0)."""
    core = np.asarray(core, float)
    return Rows(np.asarray(tk), np.asarray(ell, float), np.zeros((len(core), 0)), core, np.asarray(y, float),
                np.asarray(d, "datetime64[ns]"), np.asarray(tp, "datetime64[ns]"))


def anchor_walk(rows: Rows, spec: W.RSpec = W.RSpec(), refit=None) -> tuple:
    """Помесячный проход якоря. -> (ln F = core + ln A на всех строках, [RFit]). Строки до первого активного месяца и месяцы θ = 0 — F = core побитно."""
    lna, snaps = W.walk(rows, VARIANT, spec, None, refit)
    return rows.base_ln + lna, snaps


def pool(a, b) -> np.ndarray:
    """Равный геометрический пул без параметров: ½ ln a + ½ ln b (без S, без R, вес не подбирается)."""
    return 0.5 * np.asarray(a, float) + 0.5 * np.asarray(b, float)


def shifted(x, tk, d, k: int = SHIFT, fill=0.0) -> np.ndarray:
    """Плацебо-сдвиг: значение строки i — значение той же бумаги k сессий (строк бумаги по возрастанию даты) раньше. Первые k сессий бумаги — `fill` (число или массив
    длины n). Без переноса с конца ряда (не `np.roll`); k = 252 по умолчанию. Даты бумаги обязаны быть различны."""
    x, tk, d = np.asarray(x, float), np.asarray(tk), np.asarray(d, "datetime64[ns]")
    out = np.array(np.broadcast_to(np.asarray(fill, float), x.shape))
    for t in np.unique(tk):
        i = np.flatnonzero(tk == t)
        i = i[np.argsort(d[i], kind="stable")]
        if len(np.unique(d[i])) != len(i):
            raise ValueError(f"shifted: у бумаги {t} повторяются даты")
        if len(i) > k:
            out[i[k:]] = x[i[:-k]]
    return out


@dataclass
class AnchorParams:
    tks: np.ndarray
    a: np.ndarray
    w: float
    delta: np.ndarray | None = None   # отклонения веса по бумаге (HHi) или None
    zero: bool = False
    ok: bool = True


def _index(tks, tk) -> np.ndarray:
    pos = np.searchsorted(tks, tk)
    if (pos >= len(tks)).any() or (tks[np.minimum(pos, len(tks) - 1)] != tk).any():
        raise ValueError("у бумаги нет свободного члена: её нет в T")
    return pos


class AnchorDesign:
    """Протокол Design (`zero`, `fit`, `h`). h = a_i + (w + δ_i)·ℓ до S; штраф λ·Σδ² только на δ (при `delta=False` δ нет, λ не используется).
    `w_fixed` — вес зафиксирован (HHi над равным пулом: w = ½). Потеря — ρ_κ на уровне итога, как у LIN (`t4c7.lin.loss_grad`): δ_i входит как столбец ℓ·1[бумага i]."""
    def __init__(self, delta: bool = False, w_fixed: float | None = None):
        self.delta, self.w_fixed = delta, w_fixed

    def zero(self) -> AnchorParams:
        return AnchorParams(np.array([]), np.array([]), 0.0, None, zero=True)

    def fit(self, rows: Rows, lam: float = 0.0, maxiter: int = 500) -> AnchorParams:
        if not np.isfinite(rows.y).all() or (rows.y <= 0).any() or len(rows.tk) == 0:
            raise ValueError("fit: нужны конечные y > 0")
        tks, idx = np.unique(rows.tk, return_inverse=True)
        lnm, lk = row_stats(ticker_cm(rows), rows.tk)
        nt = len(tks)
        Xs = rows.ell[:, None] * np.eye(nt)[idx] if self.delta else np.zeros((len(idx), 0))
        wb = (0.0, 1.0) if self.w_fixed is None else (self.w_fixed, self.w_fixed)
        bnd = [(None, None)] * nt + [wb] + [(None, None)] * Xs.shape[1]
        args = (nt, idx, rows.ell, Xs, rows.base_ln, np.log(rows.y), lnm, lk, lam)
        res = minimize(loss_grad, np.zeros(nt + 1 + Xs.shape[1]), args=args, jac=True, method="L-BFGS-B", bounds=bnd, options=dict(maxiter=maxiter, ftol=1e-10))
        return AnchorParams(tks, res.x[:nt], float(res.x[nt]), res.x[nt + 1:] if self.delta else None, ok=bool(res.success))

    def h(self, p: AnchorParams, rows: Rows) -> np.ndarray:
        if p.zero:
            return np.zeros(len(rows.tk))
        pos = _index(p.tks, rows.tk)
        return p.a[pos] + (p.w + (0.0 if p.delta is None else p.delta[pos])) * rows.ell


def to_panel(rows: Rows, delta: bool = False) -> PR.Panel:
    """Панель `proc_r`: столбцы [фиктивные бумаг, ℓ] (+ ℓ·фиктивные бумаг при `delta`), ln F⁰ = core."""
    _, idx = np.unique(rows.tk, return_inverse=True)
    dm = np.eye(idx.max() + 1)[idx]
    cols = [dm, rows.ell[:, None]] + ([rows.ell[:, None] * dm] if delta else [])
    return PR.Panel(np.column_stack(cols), rows.base_ln, rows.y, rows.d, rows.tp, rows.tk)


def cfg(nt: int, delta: bool = False, **kw) -> PR.Cfg:
    """Cfg для `PR.fit_month`/`walk` над `to_panel`: без стандартизации, штраф только на δ (a и w без штрафа)."""
    pen = np.concatenate([np.zeros(nt + 1), np.ones(nt if delta else 0)])
    return PR.Cfg(std="none", pen=pen, **kw)
