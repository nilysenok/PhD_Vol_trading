"""Упрощение GJR (Ж-313 п. 5, лист Р3-GJR): симметричный GARCH(1,1) той же реализации, что основная строка GJRZ.

Всё, кроме модели, как в `gjr_close_fit`: 10-минутные бары, профиль слотов, расширяющееся окно, прогноз вперёд, проверка сходимости, продолжение
прежними параметрами после отказа. Отличие одно: `o = 0` (нет члена γ·1[r<0]); γ в таблице параметров = 0, поэтому прежние `persistence`,
`sigma2_next`, `forecast_days` применяются без изменений. Спецификация — `docs/otchety/gl3v/M7/GJR3_CARD.md`, п. 2.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ..m7 import gjr
from . import gjr_close_fit as F

NAMES3 = ("omega", "alpha[1]", "beta[1]")


def _model(r):
    from arch import arch_model
    return arch_model(r, mean="Zero", vol="GARCH", p=1, o=0, q=1, dist="normal")


def default_start(r) -> np.ndarray:
    return np.asarray(_model(r).volatility.starting_values(np.asarray(r, dtype=float)), dtype=float)


def declared_starts(var: float) -> list:
    """(ω, α, β): π0 и α0 из `F.STARTS`, β0 = π0 − α0, ω0 = (1 − π0)·var."""
    return [np.array([(1 - pi) * var, a, pi - a]) for pi, a, _g in F.STARTS]


def judge(p3: pd.Series, start: np.ndarray, var: float, flag: int) -> str:
    """Пустая строка — допустимо; иначе причина. Те же пороги, что `F.judge` (γ ≡ 0: условие α + γ > B_PAR — это α > B_PAR)."""
    v = p3.values.astype(float)
    if flag != 0 or not np.isfinite(v).all():
        return "не сошлась"
    if float(np.max(np.abs(v - start) / (np.abs(start) + 1e-12))) <= F.MOVED:
        return "решение = старту"
    if p3["omega"] <= F.OMEGA_REL * var or p3["alpha[1]"] <= F.B_PAR or p3["beta[1]"] <= F.B_PAR:
        return "параметр на границе"
    if p3["alpha[1]"] + p3["beta[1]"] >= F.PI_MAX:
        return "π на границе"
    return ""


def with_gamma0(p3: pd.Series) -> pd.Series:
    return pd.Series({"omega": p3["omega"], "alpha[1]": p3["alpha[1]"], "gamma[1]": 0.0, "beta[1]": p3["beta[1]"]})


def fit_checked(r):
    """(params 4 имени с γ = 0, номер попытки, причины прежних отказов); F.FitRefusal — ни один старт не допустим."""
    r = np.asarray(r, dtype=float)
    var = float(np.var(r))
    why = []
    for k, st in enumerate([default_start(r)] + declared_starts(var)):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = _model(r).fit(disp="off", options={"maxiter": 500}, starting_values=st)
            bad = judge(res.params, st, var, int(res.convergence_flag))
        except Exception as e:  # noqa: BLE001 — исключение подгонки = отказ попытки, причина записывается
            res, bad = None, f"исключение {type(e).__name__}"
        if not bad:
            return with_gamma0(res.params), k, why
        why.append(f"{k}: {bad}")
    raise F.FitRefusal("; ".join(why))


def filtered_s2(r_all, p4: pd.Series) -> np.ndarray:
    return np.asarray(_model(r_all).fix(p4[list(NAMES3)]).conditional_volatility, dtype=float) ** 2


def step_rows(b_all: pd.DataFrame, tk: str, Y: int, last_p=None):  # xtask: длинная — повторяет F.step_rows с заменой модели
    """Как `F.step_rows`, но модель симметричная; (DataFrame | None, флаги, параметры для следующего шага)."""
    b = b_all[b_all["date"] <= pd.Timestamp(Y, 12, 31)].reset_index(drop=True)
    cut = pd.Timestamp(Y - 1, 12, 31)
    tr = b[b["date"] <= cut]
    s = F.profile(tr)
    rt = (b["r"] / np.sqrt(b["slot"].map(s).fillna(1.0))).to_numpy()
    flag = {"ticker": tk, "step": Y, "n_fit": len(tr), "status": "ok", "attempt": -1, "retries": ""}
    try:
        p, flag["attempt"], why = fit_checked(rt[(b["date"] <= cut).to_numpy()])
        flag["retries"] = "; ".join(why)
    except F.FitRefusal as e:
        flag.update(status="fallback" if last_p is not None else "none", retries=str(e))
        p = last_p
    if p is None:
        return None, flag, None
    s2 = filtered_s2(rt, p)
    sk = s.reindex(F.typical_slots(tr, Y - 1)).fillna(1.0).to_numpy()
    last = b[b["date"].dt.year == Y].groupby("date").tail(1)
    n = last.index.to_numpy()
    nxt = gjr.sigma2_next(p, rt[n], s2[n])
    out = pd.DataFrame({"date": last["date"].to_numpy(), "ticker": tk, "step": Y})
    for h in gjr.spec.HORIZONS:
        out[f"f{h}"] = F.forecast_days(p, nxt, sk, h) / gjr.SCALE ** 2
    flag.update({"pi": gjr.persistence(p), "K": len(sk), **{k: float(p[k]) for k in gjr.NAMES}})
    return out, flag, (p if flag["status"] == "ok" else last_p)
