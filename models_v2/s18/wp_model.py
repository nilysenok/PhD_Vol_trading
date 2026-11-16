"""W5-P, формы поправки (карточка `docs/otchety/harj_struct/W5/P/CARD.md`, разд. 4): нелинейная точечная поправка против распределительной оценки той же формы.
Статус: DEVELOPMENT / HISTORICAL. Общий код с W3-K (`wk_model`, импорт без правки): `std`, `fit_point`, `calibrate`, `_ridge`, `_solve`, λ = 1e-3, L-BFGS-B.
- `quad(X)` — [1, z̃, z̃²] без взаимодействий: X = выход `wk_model.std` ([1, z̃], z̃ уже обрезан ±4), квадрат — от обрезанного z̃. Один построитель для T и R. 4 → 7 столбцов.
- `fit_dist2(Xb, Xs, e)` — ε | x ~ N(Xb·b, exp(2·Xs·s)): та же цель, что `wk_model.fit_dist` (K1), но с раздельными матрицами среднего и масштаба:
  argmin mean[Xs s + (ε − Xb b)²·e^{−2 Xs s}/2] + λ(‖b₁:‖² + ‖s₁:‖²); старт b = МНК, s = (ln sd остатков, 0…). Xs = [1] — W5-P2 (σ постоянна); Xs = Xb — K1 (проверка общего кода, побитно).
- `shape(kind, p, Xb, Xs)`: `point` — h = Xb·γ (W5-P1, P1e); `dist2` — h = Xb·b + exp(2·Xs·s)/2 = ln E[e^ε | x] по модели (W5-P2; при Xs = [1] слагаемое σ²/2 постоянно и поглощается k_T).
Детерминировано (без seeds). Оптимизатор не сошёлся или параметры не конечны — SystemExit (`wk_model._solve`)."""
from __future__ import annotations

import numpy as np

from models_v2.s18 import wk_model as M

LAM = M.LAM
KINDS = ("point", "dist2")


def quad(X: np.ndarray) -> np.ndarray:
    return np.hstack([X, X[:, 1:] ** 2])


def _obj_dist2(th, Xb, Xs, e, lam):
    p = Xb.shape[1]
    b, s = th[:p], th[p:]
    r, ls = e - Xb @ b, Xs @ s
    w = np.exp(-2.0 * ls)
    L = np.mean(ls + 0.5 * r * r * w)
    gb = -Xb.T @ (r * w) / len(e)
    gs = Xs.T @ (1.0 - r * r * w) / len(e)
    rb, rs = M._ridge(b), M._ridge(s)
    return float(L + lam * (rb @ rb + rs @ rs)), np.concatenate([gb + 2.0 * lam * rb, gs + 2.0 * lam * rs])


def fit_dist2(Xb: np.ndarray, Xs: np.ndarray, e: np.ndarray, lam: float = LAM) -> tuple:
    e = np.asarray(e, float)
    p, q = Xb.shape[1], Xs.shape[1]
    b0 = np.linalg.lstsq(Xb, e, rcond=None)[0]
    s0 = np.zeros(q)
    s0[0] = np.log(max(float(np.std(e - Xb @ b0)), 1e-6))
    th = M._solve(_obj_dist2, np.concatenate([b0, s0]), (Xb, Xs, e, lam), "dist2")
    return th[:p], th[p:]


def shape(kind: str, p, Xb: np.ndarray, Xs: np.ndarray | None = None) -> np.ndarray:
    if kind == "point":
        return M.shape("point", p, Xb)
    if kind == "dist2":
        b, s = p
        return Xb @ b + 0.5 * np.exp(2.0 * (Xs @ s))
    raise SystemExit("wp_model: вид формы %r ∉ %s" % (kind, KINDS))
