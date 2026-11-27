"""GJR-GARCH, закрытие (Ж-312 Р1-B): подгонка с проверкой сходимости, профиль сезонности, прогноз вперёд по барам.

Спецификация — `docs/otchety/gl3v/M7/GJR_CLOSE.md`. Закрытый `gjr.py` не меняется: берутся его `load_bars`, `persistence`, `sigma2_next`.
Всё, что считает параметры и профиль слотов, видит только бары с датой <= 31.12.(Y−1) (шаг Y).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ..m7 import gjr

STEPS = {"dev": tuple(range(2017, 2022)), "full": tuple(range(2017, 2026))}  # full: 2026 не входит (задание: 2017–2025)
MIN_SLOT_OBS = 100      # слот с меньшим числом обучающих баров: s = 1
SLOT_SHARE = 0.5        # типовой слот: есть не менее чем в половине сессий года Y−1
B_PAR = 1e-4            # граница: α, α + γ, β должны быть строго больше
PI_MAX = 0.999          # граница: α + γ/2 + β должно быть строго меньше
OMEGA_REL = 1e-6        # граница: ω > OMEGA_REL · дисперсия обучающей выборки
MOVED = 1e-6            # «решение ≠ старту»: наибольшее относительное отличие должно превышать
STARTS = ((0.97, 0.05, 0.05), (0.90, 0.05, 0.05), (0.80, 0.05, 0.05))  # (π0, α0, γ0), β0 = π0 − α0 − γ0/2; ω0 = (1 − π0)·var
FIRST = "G"             # слот первого бара даты (несёт ночной разрыв), независимо от часа


class FitRefusal(Exception):
    """Ни один из объявленных стартов не дал допустимого решения (отказ с записью причин)."""


def load(tk: str, scope: str) -> pd.DataFrame:
    """Бары `gjr.load_bars` (r в б.п.; бар |r| > 20 000 б.п. := 0, правило M7) + слот: FIRST у первого бара даты, иначе «ЧЧ:ММ»."""
    b = gjr.load_bars(tk, scope)
    first = ~b["date"].duplicated().to_numpy()
    b["slot"] = np.where(first, FIRST, b["begin"].dt.strftime("%H:%M"))
    return b


def profile(tr: pd.DataFrame) -> pd.Series:
    """s_k = среднее r² слота / среднее r² всех обучающих баров; слот с < MIN_SLOT_OBS барами: 1."""
    q = tr.assign(q=tr["r"] ** 2).groupby("slot")["q"].agg(["size", "mean"])
    s = q["mean"] / float((tr["r"] ** 2).mean())
    return s.where(q["size"] >= MIN_SLOT_OBS, 1.0)


def typical_slots(tr: pd.DataFrame, year: int) -> list:
    """Слоты типового дня по сессиям календарного года `year` (обучающая часть): FIRST, затем слоты со долей дней >= SLOT_SHARE."""
    y = tr[tr["date"].dt.year == year]
    n = y["date"].nunique()
    share = y[y["slot"] != FIRST].groupby("slot")["date"].nunique() / n
    return [FIRST] + sorted(share[share >= SLOT_SHARE].index)


def default_start(r: np.ndarray) -> np.ndarray:
    """Стартовые значения `arch` по умолчанию (сетка по выборочной дисперсии)."""
    return np.asarray(gjr._model(r).volatility.starting_values(np.asarray(r, dtype=float)), dtype=float)


def declared_starts(var: float) -> list:
    """Объявленные стартовые векторы (ω, α, γ, β) для повторов."""
    return [np.array([(1 - pi) * var, a, g, pi - a - g / 2.0]) for pi, a, g in STARTS]


def judge(p: pd.Series, start: np.ndarray, var: float, flag: int) -> str:
    """Пустая строка — решение допустимо; иначе причина отказа (сходимость, решение = старту, граница, π)."""
    v = p.values.astype(float)
    if flag != 0 or not np.isfinite(v).all():
        return "не сошлась"
    if float(np.max(np.abs(v - start) / (np.abs(start) + 1e-12))) <= MOVED:
        return "решение = старту"
    a, g, b = p["alpha[1]"], p["gamma[1]"], p["beta[1]"]
    if p["omega"] <= OMEGA_REL * var or a <= B_PAR or a + g <= B_PAR or b <= B_PAR:
        return "параметр на границе"
    if gjr.persistence(p) >= PI_MAX:
        return "π на границе"
    return ""


def fit_checked(r: np.ndarray):
    """(params, номер попытки, список причин прежних отказов); FitRefusal — если не прошёл ни один старт.
    Попытка 0 — старт `arch` по умолчанию, далее объявленные STARTS."""
    r = np.asarray(r, dtype=float)
    var = float(np.var(r))
    starts = [default_start(r)] + declared_starts(var)
    why = []
    for k, st in enumerate(starts):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = gjr._model(r).fit(disp="off", options={"maxiter": 500}, starting_values=st)
            bad = judge(res.params, st, var, int(res.convergence_flag))
        except Exception as e:  # noqa: BLE001 — исключение подгонки = отказ попытки, причина записывается
            res, bad = None, f"исключение {type(e).__name__}"
        if not bad:
            return res.params, k, why
        why.append(f"{k}: {bad}")
    raise FitRefusal("; ".join(why))


def forecast_days(p, nxt, sk: np.ndarray, h: int) -> np.ndarray:
    """Σ_k s_k·E σ̃²_{N+(h−1)K+k} для каждого начала: σ̃²_{N+1} = nxt, π < 1 гарантирован проверкой."""
    pi, K = gjr.persistence(p), len(sk)
    v = p["omega"] / (1.0 - pi)
    j = (h - 1) * K + np.arange(1, K + 1)
    e = v + pi ** (j - 1)[None, :] * (np.asarray(nxt, dtype=float)[:, None] - v)
    return (e * np.asarray(sk)[None, :]).sum(axis=1)


def step_rows(b_all: pd.DataFrame, tk: str, Y: int, last_p=None):
    """Основная строка, шаг Y: (DataFrame date, ticker, step, f1, f5, f22 | None; dict флагов; параметры шага).
    Бары — до конца года Y включительно. Отказ подгонки записывается в флаги (status = fallback) и шаг берёт `last_p` —
    параметры последнего допустимого шага бумаги (соглашение M7); без `last_p` строк нет (status = none)."""
    b = b_all[b_all["date"] <= pd.Timestamp(Y, 12, 31)].reset_index(drop=True)
    cut = pd.Timestamp(Y - 1, 12, 31)
    tr = b[b["date"] <= cut]
    s = profile(tr)
    rt = (b["r"] / np.sqrt(b["slot"].map(s).fillna(1.0))).to_numpy()
    flag = {"ticker": tk, "step": Y, "n_fit": len(tr), "status": "ok", "attempt": -1, "retries": ""}
    try:
        p, flag["attempt"], why = fit_checked(rt[(b["date"] <= cut).to_numpy()])
        flag["retries"] = "; ".join(why)
    except FitRefusal as e:
        flag.update(status="fallback" if last_p is not None else "none", retries=str(e))
        p = last_p
    if p is None:
        return None, flag, None
    s2 = gjr.filtered_s2(rt, p)
    slots = typical_slots(tr, Y - 1)
    sk = s.reindex(slots).fillna(1.0).to_numpy()
    last = b[b["date"].dt.year == Y].groupby("date").tail(1)
    n = last.index.to_numpy()
    nxt = gjr.sigma2_next(p, rt[n], s2[n])
    out = pd.DataFrame({"date": last["date"].to_numpy(), "ticker": tk, "step": Y})
    for h in gjr.spec.HORIZONS:
        out[f"f{h}"] = forecast_days(p, nxt, sk, h) / gjr.SCALE ** 2
    flag.update({"pi": gjr.persistence(p), "K": len(sk), **{k: float(p[k]) for k in gjr.NAMES}})
    return out, flag, (p if flag["status"] == "ok" else last_p)
