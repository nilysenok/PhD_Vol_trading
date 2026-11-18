"""W12-ME (роль B, Ж-291 разд. 8): HARNet-подобная иерархия фильтров памяти вместо окон внутреннего HAR-J (K1) гибрида S-RCK; карточка `docs/otchety/harj_struct/W12/ME/CARD.md` разд. 2–4.
Статус: DEVELOPMENT. Только расчёт (torch float64, scipy L-BFGS-B); данные — `wme_data.Inp`.
Память (x — уровни RV; логарифм — после фильтра, как ln RV_w, ln RV_m в K1; J — скачковая часть; ln RV — только вход контроля ME1u):
  M_w = Σ_{l<5} k5_l·RV_{d−l},            k5 = softmax(a5)                         (5 логитов; a5 = 0 ⇒ 1/5 — окно K1)
  M_m(s) = Σ_{l<22} k22_l·RV_{s−l},       k22_l = ω_b/n_b, ω = softmax(a22 + ln n)  (4 блока лагов 0–4, 5–9, 10–14, 15–21; n = 5, 5, 5, 7; a22 = 0 ⇒ 1/22 — окно K1)
  M_q = Σ_{m<3} v_m·M_m(d − 22m),          v = softmax(c) по доступным отводам      (иерархия: квартальная память над обучаемой месячной, расширение 22; c = 0 ⇒ среднее 66 сессий)
  J_w = Σ_{l<5} k5_l·J_{d−l}                                                        (скачковая память — тот же недельный фильтр)
  Δh = δ0 + δ_d·ln RV_d + (b_w + δ_w)·ln M_w − b_w·ln M_w⁰ + (b_m + δ_m)·ln M_m − b_m·ln M_m⁰ + δ_J·ln(1 + J_d) + δ_Jw·ln(1 + J_w) + δ_q·(ln M_q − ln M_m⁰)
  (⁰ — те же функции при нулевых логитах; b — коэффициенты K1 строки d; ln H = ln K1 + Δh: θ = 0 ⇒ H ≡ K1 побитно, включая поправку s²/2 внутри K1).
Итог: ln cfg8' = ln cfg8 + (1 − w)·Δh; Δk = ln 𝓜_K(cfg8') − ln 𝓜_K(cfg8) при θ_R S-RCK; ln F = ln F_RCK + π·((1 − w)·Δh + Δk) (π, β·g — выпущенные S-RCK).
Ряды: ME1 — всё обучается (19); ME1a — абляция: фильтры K1 закреплены, обучается выходная часть δ (7); ME1u — контроль «ML без HAR-инициализации и ограничений»:
  ln H^u = b + vᵀ tanh(W u + c), u — 22 лага ln RV и 5 лагов ln(1 + J), стандартизованных по обучающим парам; 8 скрытых, 233 параметра, случайный старт; Δh = ln H^u − ln K1 (K1 сокращается).
Публичное API: `VARS`, `NP`, `NP_U`, `names(var)`; `View(I, Y, sel, stats=None)`; `stats_of(I, sel)`; `dh(th, V, var)`; `lnf(th, V, var)`; `lnc_dev(th, V, var)`; `lnmk(lnc8, V)`; `filters(a5, a22)`;
`qlike(Y, lnF)`; `scales(V)` (масштаб штрафа, 17.11 после smoke разработки — CARD разд. 4.3; 18.11 — кэш по входам вида и векторизованные якобианы, результат побитно прежний); `penalty(th, var, lam, s)`; `loss(th, V, var, lam)`; `fit(V, var, lam, Y_level=None) -> [dict]` (K = 3 старта, `START_SEEDS`); `predict(fits, V, var) -> (lnF ансамбля, sd по стартам)`; `zeros(var)`; `x0(var, s, V)`; `bounds(var)`.
Запуск: python3 -W ignore -m models_v2.s18.wme_model (печать числа параметров)."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

import hashlib  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from models_v2.s18 import wme_data as MD  # noqa: E402

torch.set_num_threads(1)
VARS = ("ME1", "ME1a", "ME1u")
I_D, I_A5, I_A22, I_C = slice(0, 7), slice(7, 12), slice(12, 16), slice(16, 19)
NP = 19
D_NAMES = ("d0", "d_d", "d_w", "d_m", "d_J", "d_Jw", "d_q")
NBLK = np.array([5, 5, 5, 7])
BLK_OF = np.repeat(np.arange(4), NBLK)
HID, NIN = 8, MD.MONTH + MD.JL
NP_U = HID * NIN + HID + HID + 1
BND_D, BND_A = 1.0, 5.0
START_SEEDS, START_SD = (0, 1, 2), 0.05       # константы процедуры (старты ансамбля), не seeds миров; SEEDS.md
MAXITER, FTOL = 500, 1e-10


def names(var: str) -> list:
    if var == "ME1u":
        return ["u%03d" % i for i in range(NP_U)]
    return list(D_NAMES) + ["a5_%d" % i for i in range(5)] + ["a22_%d" % i for i in range(4)] + ["c_%d" % i for i in range(3)]


def stats_of(I, sel) -> tuple:
    """Стандартизация входов ME1u по обучающим парам sel (PIT: только пары пула)."""
    U = _u_raw(I, np.asarray(sel))
    return U.mean(0), U.std(0, ddof=1)


def _u_raw(I, sel) -> np.ndarray:
    return np.concatenate([np.log(I.rl[sel, : MD.MONTH]), np.log1p(I.jl[sel])], axis=1)


class View:
    def __init__(self, I, Y, sel, stats=None):
        sel = np.asarray(sel)
        t = lambda a: torch.as_tensor(np.asarray(a, float)[sel])
        self.sel, self.n = sel, len(sel)
        self.Y = None if Y is None else t(Y)
        self.rl, self.ok, self.jl = t(I.rl), t(I.ok.astype(float)), t(I.jl)
        self.lnrv, self.ln1pj, self.lnk1, self.bw, self.bm, self.w = t(I.lnrv), t(I.ln1pj), t(I.lnk1), t(I.bw), t(I.bm), t(I.w)
        self.lnc8, self.lnhc, self.lnhp, self.sc, self.sp, self.zc, self.zp = t(I.lnc8), t(I.lnhc), t(I.lnhp), t(I.sc), t(I.sp), t(I.zc), t(I.zp)
        self.thr, self.lnf_rck, self.lnc_rck, self.pi = t(I.thr), t(I.lnf_rck), t(I.lnc_rck), t(I.pi)
        z = torch.zeros(NP, dtype=torch.float64)
        self.mw0, self.mm0, self.mq0, self.jw0 = _mem(z, self)
        self.mk0 = lnmk(self.lnc8, self)
        self.s = scales(self)
        self.U = None
        if stats is not None:
            self.U = torch.as_tensor((_u_raw(I, sel) - stats[0]) / stats[1])


def filters(a5, a22) -> tuple:
    k5 = torch.softmax(a5, 0)
    e = torch.as_tensor(NBLK, dtype=torch.float64) * torch.exp(a22 - a22.max())
    om = e / e.sum()
    return k5, (om / torch.as_tensor(NBLK, dtype=torch.float64))[torch.as_tensor(BLK_OF)]


def _mem(th, V) -> tuple:
    """(ln M_w, ln M_m, ln M_q, ln(1 + J_w)) при фильтрах из th (δ не участвует)."""
    k5, k22 = filters(th[I_A5], th[I_A22])
    mt = torch.stack([V.rl[:, MD.MONTH * m: MD.MONTH * (m + 1)] @ k22 for m in range(MD.TAPS)], dim=1)
    c = th[I_C]
    e = torch.exp(c - c.max()) * V.ok
    mq = (e / e.sum(1, keepdim=True) * mt).sum(1)
    return torch.log(V.rl[:, : MD.WEEK] @ k5), torch.log(mt[:, 0]), torch.log(mq), torch.log1p(V.jl @ k5)


def _rms_jac(f, n_in: int) -> torch.Tensor:
    J = torch.autograd.functional.jacobian(f, torch.zeros(n_in, dtype=torch.float64), vectorize=True)
    return torch.sqrt((J ** 2).mean(0))


_S = {}         # кэш `scales` в процессе: ключ — sha256 входов вида и функции пути (подмена `_mem`, `filters`, `_rms_jac` в процессе — промах)


def scales(V) -> torch.Tensor:
    """Масштаб s_i параметра (вектор 19) на парах вида V при θ = 0 — среднеквадратичный вклад в Δh (CARD разд. 4.3): δ — rms своего входа
    (1, ln RV_d, ln M_w⁰, ln M_m⁰, ln(1 + J_d), ln(1 + J_w⁰), ln M_q⁰ − ln M_m⁰); a5 — rms ∂(b_w ln M_w)/∂a5; a22 — rms ∂(b_m ln M_m)/∂a22; c — rms ∂ ln M_q/∂c (ветвь без gate δ_q). Пол 1e-6.
    s не зависит от цели Y: повтор тех же пар (другой мир, seed, ряд) берётся из кэша по содержимому входов (rl, ok, jl, ln RV_d, ln(1 + J_d), b_w, b_m); якобианы — `vectorize=True` (18.11, побитно равно прежнему поэлементному)."""
    h = hashlib.sha256()
    for x in (V.rl, V.ok, V.jl, V.lnrv, V.ln1pj, V.bw, V.bm):
        h.update(x.numpy().tobytes())
    key = (V.n, h.hexdigest(), _mem, filters, _rms_jac)
    if key not in _S:
        _S[key] = _scales(V)
    return _S[key].clone()


def _scales(V) -> torch.Tensor:
    z = torch.zeros(NP, dtype=torch.float64)
    one = torch.ones(V.n, dtype=torch.float64)
    sd = torch.stack([torch.sqrt((x ** 2).mean()) for x in (one, V.lnrv, V.mw0, V.mm0, V.ln1pj, V.jw0, V.mq0 - V.mm0)])
    put = lambda sl, x: torch.cat([z[:sl.start], x, z[sl.stop:]])
    s5 = _rms_jac(lambda a: V.bw * _mem(put(I_A5, a), V)[0], 5)
    s22 = _rms_jac(lambda a: V.bm * _mem(put(I_A22, a), V)[1], 4)
    sc = _rms_jac(lambda c: _mem(put(I_C, c), V)[2], 3)
    return torch.clamp(torch.cat([sd, s5, s22, sc]), min=1e-6).detach()


def mlp(th, U):
    W = th[: HID * NIN].reshape(HID, NIN)
    c, v, b = th[HID * NIN: HID * NIN + HID], th[HID * NIN + HID: HID * NIN + 2 * HID], th[-1]
    return b + torch.tanh(U @ W.T + c) @ v


def dh(th, V, var: str):
    if var == "ME1u":
        return mlp(th, V.U) - V.lnk1
    d = th[I_D]
    mw, mm, mq, jw = (V.mw0, V.mm0, V.mq0, V.jw0) if var == "ME1a" else _mem(th, V)
    return (d[0] + d[1] * V.lnrv + (V.bw + d[2]) * mw - V.bw * V.mw0 + (V.bm + d[3]) * mm - V.bm * V.mm0
            + d[4] * V.ln1pj + d[5] * jw + d[6] * (mq - V.mm0))


def lnmk(lnc8, V):
    t = V.thr
    ec = t[:, 0] * (V.lnhc - torch.log(V.sc) - lnc8) + t[:, 2] + t[:, 4] * V.zc
    ep = t[:, 1] * (V.lnhp - torch.log(V.sp) - lnc8) + t[:, 3] + t[:, 5] * V.zp
    return torch.log(1.0 + V.sc * torch.expm1(ec) + V.sp * torch.expm1(ep))


def lnc_dev(th, V, var: str):
    """ln C' − ln C_RCK = (1 − w)·Δh + Δk."""
    dc8 = (1.0 - V.w) * dh(th, V, var)
    return dc8 + lnmk(V.lnc8 + dc8, V) - V.mk0


def lnf(th, V, var: str):
    return V.lnf_rck + V.pi * lnc_dev(th, V, var)


def qlike(Y, lnF):
    return Y * torch.exp(-lnF) + lnF - torch.log(Y) - 1.0


def penalty(th, var: str, lam: float, s=None):
    """ME1, ME1a: λ·Σ (s_i θ_i)² — штраф в шкале вклада в Δh (s — `scales` обучающего вида; без s — масштаб 1); ME1u: λ(‖W‖² + ‖v‖²)."""
    if var == "ME1u":
        return lam * ((th[: HID * NIN] ** 2).sum() + (th[HID * NIN + HID: HID * NIN + 2 * HID] ** 2).sum())
    return lam * (((th if s is None else s * th)) ** 2).sum()


def loss(th, V, var: str, lam: float):
    return qlike(V.Y, lnf(th, V, var)).mean() + penalty(th, var, lam, V.s)


def zeros(var: str) -> np.ndarray:
    return np.zeros(NP_U if var == "ME1u" else NP)


def bounds(var: str) -> list:
    if var == "ME1u":
        return [(None, None)] * NP_U
    b = [(-BND_D, BND_D)] * 7 + [(-BND_A, BND_A)] * 12
    return b if var == "ME1" else b[:7] + [(0.0, 0.0)] * 12


def x0(var: str, s: int, V) -> np.ndarray:
    """Старт s: ME1, ME1a — s = 0 точный нуль (= K1), иначе нуль + N(0; 0,05²) на свободных; ME1u — случайный (без HAR): W ~ N(0; 1/27), v ~ N(0; 1/8), c = 0, b = ln mean Y пула."""
    rng = np.random.default_rng(START_SEEDS[s])
    if var == "ME1u":
        x = np.zeros(NP_U)
        x[: HID * NIN] = rng.normal(0.0, 1.0 / np.sqrt(NIN), HID * NIN)
        x[HID * NIN + HID: HID * NIN + 2 * HID] = rng.normal(0.0, 1.0 / np.sqrt(HID), HID)
        x[-1] = float(np.log(V.Y.mean()))
        return x
    x = np.zeros(NP) if s == 0 else rng.normal(0.0, START_SD, NP)
    if var == "ME1a":
        x[7:] = 0.0
    return x


def fit(V, var: str, lam: float) -> list:
    """K = 3 старта L-BFGS-B (maxiter 500, ftol 1e-10), градиент autograd; -> [dict(theta, fun, nit, gnorm, ok)] по стартам (все входят в ансамбль)."""
    def fun(x):
        v = torch.as_tensor(x).clone().requires_grad_(True)
        f = loss(v, V, var, lam)
        f.backward()
        return float(f), v.grad.numpy().astype(float)
    out = []
    for s in range(len(START_SEEDS)):
        r = minimize(fun, x0(var, s, V), jac=True, method="L-BFGS-B", bounds=bounds(var), options=dict(maxiter=MAXITER, ftol=FTOL))
        g = fun(r.x)[1]
        free = np.array([lo != hi for lo, hi in bounds(var)])
        out.append(dict(theta=r.x, fun=float(r.fun), nit=int(r.nit), gnorm=float(np.max(np.abs(g[free]))) if free.any() else 0.0, ok=bool(np.isfinite(r.fun) and np.isfinite(r.x).all())))
    return out


def predict(fits: list, V, var: str) -> tuple:
    """(ln F = среднее ln F по стартам (геометрический ансамбль), sd ln F по стартам)."""
    L = np.stack([lnf(torch.as_tensor(f["theta"]), V, var).detach().numpy() for f in fits])
    return L.mean(0), L.std(0)


if __name__ == "__main__":
    print("параметров: ME1 %d (свободных 19), ME1a 7, ME1u %d; стартов ансамбля %d" % (NP, NP_U, len(START_SEEDS)))
    sys.exit(0)
