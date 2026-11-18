"""W12-CL, классические ориентиры на RV SBER (Ж-291 разд. 16; карточка `docs/otchety/harj_struct/W12/CL/CARD.md`): HARQ-J (BPQ 2016) и Realized GARCH (Hansen–Huang–Shek 2012).
Статус: DEVELOPMENT / HISTORICAL; перенос известных моделей, не новый метод. Единицы: RV = 1e4·Σr² (%²), RQ = (K/3)·Σ(100 r)⁴, r_oc = 100·Σr (open-to-close основной сессии).
HARQ-J (лог-форма проекта, `models_v2/s9/hv2_harq.py`): ln RV_{s+1} = b0 + (b_d + b_dQ·q_s)·ln RV_s + b_w ln RV_w,s + b_m ln RV_m,s + b_J ln(1+J_s) + e; q_s = z(ln √RQ_s) (среднее и sd — по сессиям пула, ddof 1);
  RV_w, RV_m — средние уровней за 5 / 22 дня (включая s); МНК; прогноз E[RV_{s+1}] = exp(f + σ̂²/2), σ̂² = rss/(n − 6) — поправка обратного преобразования для гауссовой e (объявлена; не QLIKE-подгонка).
Realized GARCH, лог-линейная форма (HHS (4)–(5), p = q = 1): ln h_t = ω + β ln h_{t−1} + γ ln x_{t−1}; ln x_t = ξ + φ ln h_t + τ1 z_t + τ2 (z_t² − 1) + u_t; r_t = √h_t z_t; x_t = RV_t; z ~ N(0,1), u ~ N(0, σ_u²) независимы.
  QMLE (гауссово): ℓ = −½ Σ [ln h_t + r_t²/h_t + ln σ_u² + u_t²/σ_u²] (HHS, разд. 2.3 / QMLE: у них ln σ_u² и u_t²/σ_u² — как здесь).
  Прогноз целевой RV: ln h_{t+1} = ω + β ln h_t + γ ln x_t известен в t, z_{t+1}, u_{t+1} не зависят от I_t, поэтому
  E[x_{t+1} | I_t] = exp(ξ + φ ln h_{t+1}) · e^{σ_u²/2} · E exp(τ1 z + τ2 (z² − 1)),  E exp(τ1 z + τ2 z²) = (1 − 2τ2)^{-1/2} exp(τ1²/(2(1 − 2τ2))), τ2 < ½
  => F = exp(ξ + φ ln h_{t+1} + σ_u²/2 − τ2) (1 − 2τ2)^{-1/2} exp(τ1²/(2(1 − 2τ2))). Это E[RV], не h (дисперсия доходности) и не exp(E ln x). Распределение z — гауссово (допущение прогнозной формулы, QMLE его не требует); проверка Монте-Карло — `wcl_chk`.
  ln h_0 каждой цепочки (первая сессия выборки и первая сессия каждого сегмента после остановки 2022) := h0 = ln mean(RV) по выборке оценки (сессии ≤ D) — одно правило. Границы параметров — `BND`. Старты фиксированы (`starts`), итог — минимум цели; ничья ≤ 1e-12 — первый.
API: `harq_x`, `ols`, `harq_pred`, `filt`, `nll`, `fit_rg`, `rg_forecast`, `rg_f_formula`; синтетика: `TH`, `BQ`, `day_of`, `calendar`, `world_rg`, `world_harq`, `table`, `joint`."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numba import njit  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from models_v2 import daily as D  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402

BND = [(-6, 6), (-0.5, 0.995), (-1, 2), (-6, 6), (0.05, 3), (-1, 1), (-0.45, 0.4), (np.log(1e-3), np.log(3.0))]   # ω, β, γ, ξ, φ, τ1, τ2, ln σ_u²
BIG = 1e10


def harq_x(lnrv, q, lnw, lnm, lnj) -> np.ndarray:
    """n×6: [1, ln RV, q·ln RV, ln RV_w, ln RV_m, ln(1+J)]."""
    return np.column_stack([np.ones(len(lnrv)), lnrv, q * lnrv, lnw, lnm, lnj])


def ols(X: np.ndarray, y: np.ndarray) -> tuple:
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    return b, float(e @ e / (len(y) - X.shape[1]))


def harq_pred(X: np.ndarray, b: np.ndarray, s2: float) -> np.ndarray:
    return np.exp(X @ b + 0.5 * s2)


@njit(cache=False)
def filt(lx, reset, th, h0):
    n = len(lx)
    lh = np.empty(n)
    for t in range(n):
        lh[t] = h0 if (t == 0 or reset[t]) else th[0] + th[1] * lh[t - 1] + th[2] * lx[t - 1]
    return lh


@njit(cache=False)
def nll(r, lx, reset, th, h0):
    lh = filt(lx, reset, th, h0)
    su2 = np.exp(th[7])
    s = 0.0
    for t in range(len(lx)):
        h = np.exp(lh[t])
        z = r[t] / np.sqrt(h)
        u = lx[t] - th[3] - th[4] * lh[t] - th[5] * z - th[6] * (z * z - 1.0)
        s += lh[t] + r[t] * r[t] / h + th[7] + u * u / su2
    return 0.5 * s / len(lx)


def _f(th, r, lx, reset, h0) -> float:
    v = nll(r, lx, reset, th, h0)
    return float(v) if np.isfinite(v) else BIG


def _grad(th, r, lx, reset, h0) -> np.ndarray:
    g = np.empty(len(th))
    for i in range(len(th)):
        e = np.zeros(len(th))
        e[i] = 1e-6 * max(1.0, abs(th[i]))
        g[i] = (_f(th + e, r, lx, reset, h0) - _f(th - e, r, lx, reset, h0)) / (2 * e[i])
    return g


def starts(r, lx) -> list:
    """Два фиксированных старта; ω, ξ — из условия среднего уровня (ℓh = ln mean r², L = mean ln x)."""
    lh, L = np.log(np.mean(r ** 2)), float(np.mean(lx))
    out = []
    for be, ga, ph, t1, t2, su in ((0.55, 0.40, 1.0, -0.05, 0.07, 0.15), (0.80, 0.17, 0.9, 0.0, 0.05, 0.20)):
        out.append(np.array([lh * (1 - be) - ga * L, be, ga, L - ph * lh, ph, t1, t2, np.log(su)]))
    return out


def fit_rg(r, lx, reset) -> dict:
    """QMLE: L-BFGS-B, градиент — центральные разности; -> dict(th, nll, ok, h0, start)."""
    h0 = float(np.log(np.mean(np.exp(lx))))
    best = None
    for k, s0 in enumerate(starts(r, lx)):
        res = minimize(_f, np.clip(s0, [b[0] for b in BND], [b[1] for b in BND]), args=(r, lx, reset, h0), jac=_grad, method="L-BFGS-B", bounds=BND,
                       options=dict(maxiter=300, ftol=1e-10, gtol=1e-7))
        if best is None or res.fun < best["nll"] - 1e-12:
            best = dict(th=res.x.copy(), nll=float(res.fun), ok=bool(res.success), h0=h0, start=k)
    return best


def rg_f_formula(th, lh_next) -> np.ndarray:
    """E[RV_{t+1} | I_t] при ln h_{t+1} = lh_next (формула в docstring)."""
    t1, t2, su2 = th[5], th[6], np.exp(th[7])
    return np.exp(th[3] + th[4] * lh_next + 0.5 * su2 - t2) * (1 - 2 * t2) ** -0.5 * np.exp(t1 ** 2 / (2 * (1 - 2 * t2)))


def rg_forecast(th, lh, lx) -> np.ndarray:
    return rg_f_formula(th, th[0] + th[1] * lh + th[2] * lx)


# ---- синтетика (миры генерируются последовательно; реальная RV не участвует: от rck берутся только даты пар и F = S-RCK для fallback)
TH = np.array([0.09, 0.55, 0.40, -0.10, 1.0, -0.05, 0.07, np.log(0.15)])    # ω, β, γ, ξ, φ, τ1, τ2, ln σ_u² (мир RG; π = β + φγ = 0,95)
BQ = np.array([0.02, 0.35, -0.08, 0.30, 0.30, 0.05])                         # b0, b_d, b_dQ, b_w, b_m, b_J (мир HARQ); σ_e = 0,35


def day_of(df: pd.DataFrame) -> dict:
    """Таблица сессий (индекс date; rv, rq, j, roc, seg, rv_w, rv_m) -> dict массивов."""
    return dict(date=df.index.to_numpy("datetime64[ns]"), seg=df["seg"].to_numpy(int), rv=df["rv"].to_numpy(float), rq=df["rq"].to_numpy(float), j=df["j"].to_numpy(float),
                rvw=df["rv_w"].to_numpy(float), rvm=df["rv_m"].to_numpy(float), roc=df["roc"].to_numpy(float))


def calendar(start: str = "2014-06-02") -> tuple:
    fr = pd.read_parquet(WFD.RCK, columns=["d", "t_plus", "F"])               # rv не читается
    return fr, pd.DatetimeIndex(sorted(set(pd.bdate_range(start, "2017-12-29")) | set(fr["d"]) | set(fr["t_plus"])))


def world_rg(rng, n: int, th=TH) -> tuple:
    om, be, ga, xi, ph, t1, t2, lsu = th
    z, u = rng.standard_normal(n), rng.standard_normal(n) * np.exp(lsu / 2)
    lh, lx, r = np.empty(n), np.empty(n), np.empty(n)
    for t in range(n):
        lh[t] = (om + ga * xi) / (1 - be - ga * ph) if t == 0 else om + be * lh[t - 1] + ga * lx[t - 1]
        lx[t] = xi + ph * lh[t] + t1 * z[t] + t2 * (z[t] ** 2 - 1) + u[t]
        r[t] = np.exp(lh[t] / 2) * z[t]
    return r, lx, lh


def world_harq(rng, n: int, b=BQ, se: float = 0.35) -> tuple:
    e, lq, ub = rng.standard_normal(n) * se, rng.standard_normal(n), rng.uniform(0, 0.3, n)
    rv = np.empty(n)
    rv[:22] = np.exp(1.0 + e[:22])
    for t in range(22, n):
        s = t - 1
        f = b[0] + (b[1] + b[2] * lq[s]) * np.log(rv[s]) + b[3] * np.log(rv[s - 4:s + 1].mean()) + b[4] * np.log(rv[s - 21:s + 1].mean()) + b[5] * np.log1p(ub[s] * rv[s])
        rv[t] = np.exp(f + e[t])
    return rv, np.exp(2 * lq), ub * rv


def table(dates, rv, rq, j, roc) -> dict:
    return day_of(D.add_windows(pd.DataFrame(dict(rv=rv, rq=rq, j=j, roc=roc), index=dates)))


def joint(seed: int, start: str = "2014-06-02", after=None, one=None) -> tuple:
    """-> (day, frame): мир RG (r, x) + RQ, J; frame.rv — синтетическая RV на t⁺. `after` / `one` — подмена сессий > after / одной сессии (мутанты PIT)."""
    fr, s = calendar(start)
    rng = np.random.default_rng(seed)
    r, lx, _ = world_rg(rng, len(s))
    rv = np.exp(lx)
    rq, j = rv ** 2 * np.exp(0.5 * rng.standard_normal(len(s))), rv * rng.uniform(0, 0.3, len(s))
    m = (s > pd.Timestamp(after)) if after is not None else (s == pd.Timestamp(one)) if one is not None else np.zeros(len(s), bool)
    rv, rq, j, r = np.where(m, rv * 5, rv), np.where(m, rq * 3, rq), np.where(m, 0.0, j), np.where(m, -2 * r, r)
    return table(s, rv, rq, j, r), fr.assign(rv=rv[np.searchsorted(s, pd.DatetimeIndex(fr["t_plus"]))])
