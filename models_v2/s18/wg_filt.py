"""W2-G (Ж-275 п. 1, Ж-276 п. 4; карточка `docs/otchety/harj_struct/W2/G/CARD.md`, разд. «Формула клеток»): клетки факторного плана «порядок баров × перенос через ночь» над фильтром W1-A.
Статус: DEVELOPMENT / HISTORICAL. Фильтр — `wa_filt._filt` / `wa_filt.filt` без изменений (импорт); ничего не читает и не пишет.
Клетка (o, n): o = 1 — бары дня в исходном порядке, 0 — перестановка π_s^j = default_rng([j, ordinal(s)]).permutation(K_s) (r и m вместе, только внутри дня);
n = 1 — перенос через ночь (сброс только по сегменту `seg`, как W1-A), 0 — сброс λ = ω в начале каждой сессии.
Публичное API:
- `permute(prep, j) -> (a, lm)`: бары каждой сессии в порядке π^j (j = 0 — та же перестановка, что у W1-A1b: `prep["pa"]`, `prep["plm"]`).
- `resets(prep, n) -> bool (S,)`: n = 1 — `prep["reset"]`, n = 0 — все True.
- `fit_fixed(a, lm, start, reset, s_end, fixed, ll_from=WARM) -> (θ, info)`: ML как `wa_filt.fit` (те же границы, старты на свободных координатах, L-BFGS-B, минимум, ничья — первый старт), координаты `fixed` {индекс: значение} закреплены;
  при пустом `fixed` — побитно `wa_filt.fit`. Индексы θ = (ω 0, φ 1, κ 2, ν 3, φ_N 4).
- `REFIT` — правило сопоставимого переобучения клетки: {'01': закреплён φ := φ^Y_dyn, '10': φ_N := 0 (снят сбросом), '00': φ := φ^Y_dyn, φ_N := 0}; `fixed_of(cell, th_dyn)`.
- `at_bound(θ, fixed, tol=1e-3) -> list[int]`: свободные координаты ближе tol·(hi − lo) к границе (правило невырожденности карточки)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from models_v2.s18 import wa_filt as WF

WARM, BOUNDS, STARTS_PHI = WF.WARM, WF.BOUNDS, WF.STARTS_PHI
REFIT = {"01": (1,), "10": (4,), "00": (1, 4)}


def permute(prep: dict, j: int) -> tuple:
    a, lm, st = prep["a"], prep["lm"], prep["start"]
    pa, plm = a.copy(), lm.copy()
    for s, d in enumerate(prep["days"]):
        p = np.random.default_rng([int(j), d.toordinal()]).permutation(int(st[s + 1] - st[s]))
        pa[st[s]:st[s + 1]], plm[st[s]:st[s + 1]] = a[st[s]:st[s + 1]][p], lm[st[s]:st[s + 1]][p]
    return pa, plm


def resets(prep: dict, n: int) -> np.ndarray:
    return np.asarray(prep["reset"], bool).copy() if n == 1 else np.ones(len(prep["reset"]), bool)


def fixed_of(cell: str, th_dyn) -> dict:
    return {i: (float(th_dyn[1]) if i == 1 else 0.0) for i in REFIT[cell]}


def fit_fixed(a, lm, start, reset, s_end: int, fixed: dict, ll_from: int = WARM) -> tuple:
    a, lm, st, rs = WF._cut(np.asarray(a, float), np.asarray(lm, float), np.asarray(start, np.int64), np.asarray(reset, np.bool_), s_end)
    if s_end <= ll_from + 250:
        raise ValueError("fit_fixed: мало сессий для правдоподобия (%d)" % s_end)
    free = [i for i in range(5) if i not in fixed]
    nb = float(st[-1] - st[ll_from])
    om0 = float(np.log(np.mean(a[st[ll_from]:])))
    base = np.zeros(5)
    for i, v in fixed.items():
        base[i] = float(v)

    def full(v):
        x = base.copy()
        x[free] = v
        return x

    def nll(v):
        x = full(v)
        ll, _ = WF._filt(x[0], x[1], x[2], x[3], x[4], a, lm, st, rs, ll_from)
        return -ll / nb if np.isfinite(ll) else 1e10
    runs = [minimize(nll, np.array([om0, *p])[free], method="L-BFGS-B", bounds=[BOUNDS[i] for i in free], options=dict(maxiter=500, ftol=1e-13, gtol=1e-9)) for p in STARTS_PHI]
    j = int(np.argmin([r.fun for r in runs]))
    return full(runs[j].x), dict(nll=[float(r.fun) for r in runs], best=j, nit=[int(r.nit) for r in runs], ok=[bool(r.success) for r in runs], n_bars=int(nb), free=free)


def at_bound(th, fixed: dict, tol: float = 1e-3) -> list:
    out = []
    for i, (lo, hi) in enumerate(BOUNDS):
        if i not in fixed and min(th[i] - lo, hi - th[i]) < tol * (hi - lo):
            out.append(i)
    return out
