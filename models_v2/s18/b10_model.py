"""S-B10-IMPL-1 (Ж-260; `S_B10_SPEC.md`, разд. 1.2–1.5, 10.2): потеря обучения Б10 на уровне конечного прогноза F, масштаб штрафа ω, L-BFGS-B с перезапусками. Только расчёт.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. `r_loss`, `cm_model` — импорт без правок. Вид "c" (b ≡ 0) делегирует `RL.loss_r` / `RL.fit_r` ("CK") — та же арифметика, что у S-RCK.
Публичное API:
- `KINDS = ("joint", "pi", "c")`: joint — v = (θ (6), b (2)); pi — v = b (2), θ ≡ 0 (C = C⁰); c — v = θ (6). `NAMES_B = ("b_0", "b_1")`, `B_BOUND = 3.0`, `SD_B = 0.5`.
- `view(D, lv, sel, s, c0=None)`: `RL.view` + состояние s_j дня d_j (не t⁺), logit π^base (`lv.pi` = π^base) и C⁰ (c0, по умолчанию cfg8 = `D.c8`; у S-B10S — `rck.C`). Массивы c0, s — на всех парах.
- `omega(V, T=None) -> (ω_0, ω_1)` — разд. 1.4 по C⁰ вида; T — позиции строк V (None — все строки V); в T нет пар состояния s ⇒ ω_s = 0.
- `x0_of(V, kind) -> x⁰ = RV/F(0, 0)`; `stats(V, kind, mode, T=None) -> (ω, c, m)` — ω по T, c, m = `RL.clip_stats(x⁰[T])` (R) или (∞, 1) (plain).
- `ln_f(theta, b, V, kind)` (torch): (1 − π̃)·ln B + π̃·ln C + βg, π̃ = sigmoid(logit π^base + b_s) без ветки (разд. 1.3); `loss(v, V, kind, lam, c, m, mode, omega, shift=0)`: mode "R" — mean ρ_κ(ln RV − ln F − ln m), κ = c/m; "plain" — обычная QLIKE уровня F;
  штраф λ(‖θ‖² + Σ_s (ω_s b_s)²); `shift` — диагностика балла уровня (в обучении 0).
- `starts(kind, seeds)`: θ — `CM._x0("CK", r)`, b — 0 при r = 0, иначе N(0; SD_B²) из `default_rng(1000 + r)`, обрезано в границы; `bounds(kind)`: θ — `CM.bounds("CK")`, b ∈ [−3; 3].
- `fit_full(V, kind, lam, c, m, mode, omega, seeds=RL.SEEDS) -> (v_best, spread, runs)`: runs = [(r, L, θ, b)], v_best — минимум штрафованной L (ничья — меньший r), spread = max L − min L; b состояния без пар в V — 0 (граница (0, 0)); у вида "c" runs — одно решение с r = −1.
Запуск: `python3 -W ignore -m models_v2.s18.b10_model --check-nest | --check-grad | --check-pit | --synth` (только чтение; код — `b10_model_chk.py`)."""
from __future__ import annotations

import math
import sys

import torch  # noqa: I001  (первым: потоки torch до lightgbm / xgboost, класс № 152)

import numpy as np
from scipy.optimize import minimize
from scipy.special import logit

from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_loss as RL

torch.set_num_threads(1)
KINDS, NAMES_B, B_BOUND, SD_B = ("joint", "pi", "c"), ("b_0", "b_1"), 3.0, 0.5


def view(D, lv, sel, s, c0=None):
    V, sel = RL.view(D, lv, sel), np.asarray(sel)
    V.s = torch.as_tensor(np.asarray(s, int)[sel])
    V.lg = torch.as_tensor(logit(np.asarray(lv.pi, float))[sel])
    V.c0 = V.c8 if c0 is None else torch.as_tensor(np.asarray(c0, float)[sel])
    return V


def omega(V, T=None) -> tuple:
    T = np.arange(len(V.s)) if T is None else np.asarray(T)
    pi, s = V.l_pi.numpy()[T], V.s.numpy()[T]
    act = pi * (1.0 - pi) * (np.log(V.c0.numpy()[T]) - V.l_lnb.numpy()[T])
    den = math.sqrt(float(np.mean(pi ** 2)))
    return tuple(math.sqrt(float(np.mean(act[s == k] ** 2))) / den if (s == k).any() else 0.0 for k in (0, 1))


def x0_of(V, kind: str = "joint") -> np.ndarray:
    """x⁰ = RV / F(0, 0) пар V: ноль всех обучаемых параметров вида, собственное состояние, C⁰ вида."""
    z = torch.zeros(CM.NP + 2, dtype=torch.float64)
    return (V.rv * torch.exp(-ln_f(z[:CM.NP], z[CM.NP:], V, kind))).numpy()


def stats(V, kind: str = "joint", mode: str = "R", T=None) -> tuple:
    """(ω, c, m) по парам T (позиции строк V, None — все): c, m = `RL.clip_stats(x⁰, T)` (mode "R") или (∞, 1) ("plain")."""
    T = np.arange(len(V.s)) if T is None else np.asarray(T)
    c, m = RL.clip_stats(x0_of(V, kind), T) if mode == "R" else (float("inf"), 1.0)
    return omega(V, T), c, m


def split(v, kind: str) -> tuple:
    return (v[:CM.NP], v[CM.NP:]) if kind == "joint" else ((None, v) if kind == "pi" else (v, None))


def ln_f(theta, b, V, kind: str):
    if kind == "c":
        return RL.ln_f(RL.lnc_of(theta, V, "CK"), V)
    lnc = torch.log(V.c0) if kind == "pi" else torch.log(V.c0 * CM.forward(theta, V, "CK")["M"])
    pi = torch.sigmoid(V.lg + b[V.s])
    return (1.0 - pi) * V.l_lnb + pi * lnc + V.l_bg


def loss(v, V, kind: str, lam: float, c: float, m: float, mode: str = "R", omega=(1.0, 1.0), shift=0.0):
    if kind == "c":
        return RL.loss_r(v, V, "CK", lam, c, m, mode, True, shift)
    th, b = split(v, kind)
    u = torch.log(V.rv) - ln_f(th, b, V, kind) - shift
    if mode not in ("R", "plain"):
        raise ValueError(mode)
    r = RL.rho(u - math.log(m), c / m) if mode == "R" else torch.exp(u) - u - 1.0
    pen = lam * ((torch.as_tensor(np.asarray(omega, float)) * b) ** 2).sum()
    return r.mean() + (pen if th is None else pen + CM.penalty(th, lam))


def _b0(r: int) -> np.ndarray:
    return np.zeros(2) if r == 0 else np.clip(np.random.default_rng(1000 + r).normal(0.0, SD_B, 2), -B_BOUND, B_BOUND)


def starts(kind: str, seeds=RL.SEEDS) -> list:
    return [np.concatenate([CM._x0("CK", r)] * (kind != "pi") + [_b0(r)] * (kind != "c")) for r in seeds]


def bounds(kind: str) -> list:
    return CM.bounds("CK")[: CM.NP * (kind != "pi")] + [(-B_BOUND, B_BOUND)] * 2 * (kind != "c")


def fit_full(V, kind: str, lam: float, c: float, m: float, mode: str, omega, seeds=RL.SEEDS, maxiter: int = 500) -> tuple:
    if kind == "c":
        th = RL.fit_r(V, "CK", lam, c, m, mode, seeds)[0]
        L = float(loss(torch.as_tensor(th), V, "c", lam, c, m, mode))
        return th, 0.0, [(-1, L, th, np.zeros(2))]
    off, bnd, x0s = CM.NP * (kind != "pi"), bounds(kind), starts(kind, seeds)
    for k, n in enumerate(np.bincount(V.s.numpy(), minlength=2)):    # состояния без пар: b_s := 0
        if n == 0:
            bnd[off + k] = (0.0, 0.0)
            for x0 in x0s:
                x0[off + k] = 0.0

    def fun(x):
        v = torch.as_tensor(x).clone().requires_grad_(True)
        f = loss(v, V, kind, lam, c, m, mode, omega)
        f.backward()
        return float(f), v.grad.numpy().astype(float)
    res = [minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=bnd, options=dict(maxiter=maxiter, ftol=1e-10)) for x0 in x0s]
    L = np.array([r.fun for r in res])
    runs = [(int(r), float(L[i]), res[i].x[:CM.NP] if off else np.zeros(CM.NP), res[i].x[off:]) for i, r in enumerate(seeds)]
    return res[int(np.argmin(L))].x, float(L.max() - L.min()), runs


if __name__ == "__main__":
    from models_v2.s18 import b10_model_chk
    sys.exit(b10_model_chk.main(sys.argv[1:]))
