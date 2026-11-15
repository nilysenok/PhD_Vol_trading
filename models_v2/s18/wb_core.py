"""W1-B (Ж-274, команда B; `docs/otchety/harj_struct/W1/B/CARD.md` разд. 2, 7): аналоги состояния рынка как память обучения C-K под процедурой R.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Только расчёт; данные — через `cm_walk.inputs`, `cm_feat.load_feat`, `r_loss` (импорт, без правок).
Публичное API:
- `KINDS` = ("sim", "perm", "rec", "unif"): W1-B1 (веса по сходству), W1-B1a (те же веса случайной перестановкой), W1-B1b (те же веса по давности), unif — w ≡ 1 (вложение S-RCK, только проверка).
- `ALPHA` = 0,5 (k = ⌈α·|T|⌉), `SEED` = 20261115 (перестановка B1a), `AXES` — имена осей z.
- `state_of(x, feat) -> (n, 3)`: z = (ln c_m, ln(c_w/c_m), ln(ŝ_c/(1 − ŝ_c))) строки дня d пары (окна сессий ≤ d).
- `sim_weights(Z, T, q) -> w`: μ, σ (ddof 0) по T; δ = ‖(z_i − z_q)/σ‖; h — k-е по величине δ; w = (1 − (δ/h)³)³·1[δ < h]. Запрос q не в T (иначе отказ).
- `weights(kind, Z, T, q, key) -> w`: sim; perm — w[перестановка], rng = default_rng((SEED, *key)); rec — sort(w) по возрастанию на T по возрастанию t⁺ (самой недавней — наибольший); unif — единицы.
- `wquant(x, w, q)`: взвешенный квантиль типа 7 по точкам с w > 0 (при w ≡ 1 = `np.quantile` linear); `clip_stats_w(x0, w) -> (c, m)`.
- `loss_w(v, V, lam, c, m, wn)`: Σ wn·ρ_κ(ln(RV/(m·F(θ)))) + λ‖θ‖² (wn = w/Σw); `fit_w(V, lam, c, m, wn) -> θ`: L-BFGS-B, старты и границы `r_loss._starts` (5 перезапусков, минимум; ничья — меньший seed).
- `local_fit(ctx, Z, T, q, kind, key, lams) -> dict(theta: {λ: θ}, c, m, neff, age)`: подгонка запроса q на памяти T для каждого λ."""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy.optimize import minimize

from models_v2.s18 import r_loss as RL

torch.set_num_threads(1)
KINDS = ("sim", "perm", "rec", "unif")
ALPHA, SEED, ARCH = 0.5, 20261115, "CK"
AXES = ("ln_c_m", "ln_cw_cm", "logit_sc")


def state_of(x, feat) -> np.ndarray:
    import pandas as pd
    i = feat.index.get_indexer(pd.DatetimeIndex(x["d"]))
    if (i < 0).any():
        raise SystemExit("дата пары не на сетке сессий C")
    cm, cw, sc = (feat[k].to_numpy(float)[i] for k in ("c_m", "c_w", "sc"))
    Z = np.column_stack([np.log(cm), np.log(cw / cm), np.log(sc / (1.0 - sc))])
    if not np.isfinite(Z).all():
        raise SystemExit("нефинитное состояние z")
    return Z


def sim_weights(Z, T, q) -> np.ndarray:
    T = np.asarray(T)
    if np.any(T == q):
        raise ValueError("запрос в своей памяти")
    ZT = Z[T]
    mu, sd = ZT.mean(axis=0), ZT.std(axis=0)
    if not (sd > 0).all():
        raise ValueError("нулевой разброс оси z на T")
    dl = np.sqrt((((ZT - Z[q]) / sd) ** 2).sum(axis=1))
    k = int(math.ceil(ALPHA * len(T)))
    h = float(np.partition(dl, k - 1)[k - 1])
    if not h > 0:
        raise ValueError("нулевая ширина ядра")
    return np.where(dl < h, (1.0 - (dl / h) ** 3) ** 3, 0.0)


def weights(kind: str, Z, T, q, key) -> np.ndarray:
    if kind == "unif":
        return np.ones(len(T))
    w = sim_weights(Z, T, q)
    if kind == "sim":
        return w
    if kind == "perm":
        return w[np.random.default_rng((SEED,) + tuple(int(k) for k in key)).permutation(len(w))]
    if kind == "rec":
        return np.sort(w)
    raise ValueError(kind)


def wquant(x, w, q: float) -> float:
    x, w = np.asarray(x, float), np.asarray(w, float)
    s = w > 0
    x, w = x[s], w[s]
    o = np.argsort(x, kind="stable")
    x, w = x[o], w[o]
    S = np.cumsum(w)
    p = (S - w) / (S[-1] - w[-1])
    return float(np.interp(q, p, x))


def clip_stats_w(x0, w) -> tuple:
    x0, w = np.asarray(x0, float), np.asarray(w, float)
    c = wquant(x0, w, RL.Q)
    return c, float((w * np.minimum(x0, c)).sum() / w.sum())


def loss_w(v, V, lam: float, c: float, m: float, wn):
    u = torch.log(V.rv) - RL.ln_f(RL.lnc_of(v, V, ARCH), V)
    return (wn * RL.rho(u - math.log(m), c / m)).sum() + RL.penalty_of(v, ARCH, lam)


def fit_w(V, lam: float, c: float, m: float, wn, maxiter: int = 500) -> np.ndarray:
    def fun(x):
        v = torch.as_tensor(x).clone().requires_grad_(True)
        f = loss_w(v, V, lam, c, m, wn)
        f.backward()
        return float(f), v.grad.numpy().astype(float)
    x0s, bnd = RL._starts(V, ARCH, RL.SEEDS, True)
    runs = [minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=bnd, options=dict(maxiter=maxiter, ftol=1e-10)) for x0 in x0s]
    return runs[int(np.argmin([r.fun for r in runs]))].x


def local_fit(ctx, Z, T, q, kind: str, key, lams) -> dict:
    """Память T (позиции пар по возрастанию t⁺) для запроса q; unif — боевые `r_loss.clip_stats` / `fit_r` (вложение S-RCK)."""
    T = np.asarray(T)
    w = weights(kind, Z, T, q, key)
    age = np.arange(len(T))[::-1].astype(float)          # 0 — самая недавняя пара T
    out = dict(neff=float(w.sum() ** 2 / (w ** 2).sum()), age=float((w * age).sum() / w.sum()), theta={})
    if kind == "unif":
        out["c"], out["m"] = RL.clip_stats(ctx.x0_train, T)
        for lam in lams:
            out["theta"][lam] = RL.fit_r(ctx.view_train(T), ARCH, lam, out["c"], out["m"], "R", corr=True)[0]
        return out
    s = w > 0
    Tq, wq = T[s], w[s]
    out["c"], out["m"] = clip_stats_w(ctx.x0_train[Tq], wq)
    V, wn = ctx.view_train(Tq), torch.as_tensor(wq / wq.sum())
    for lam in lams:
        out["theta"][lam] = fit_w(V, lam, out["c"], out["m"], wn)
    return out
