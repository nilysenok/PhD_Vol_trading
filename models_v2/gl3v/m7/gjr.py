"""GJR-GARCH(1,1,1), нормальное распределение, нулевое среднее: многошаговый прогноз RV дня t+h (карточка разд. 2).

Подгонка — один раз на шаг Y по барам даты <= 31.12.(Y-1); внутри года параметры фиксированы (`.fix`), фильтр дисперсии
причинный (σ²_N по барам <= N). Прогноз на закрытии дня t: σ²_{N+1} из рекурсии, затем E σ²_{N+j} = V + π^{j-1}(σ²_{N+1} − V);
бары дня t+h — позиции N+(h−1)n̂+1 … N+h·n̂, n̂ — медиана числа баров последних 5 сессий. F_now — «как печатано» (Σσ² баров дня t).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import spec

SCALE = 1e4  # доходности в б.п.; дисперсия делится на SCALE² при выходе
ARTEFACT = 20000.0  # |r| в одном 10-мин баре > 20 000 б.п. (цена ×7) — дефект данных, доходность бара := 0 (↺ карточки)
NAMES = ("omega", "alpha[1]", "gamma[1]", "beta[1]")


def load_bars(tk: str, scope: str) -> pd.DataFrame:
    """Все 10-мин бары <= отсечки scope; r — лог-доходность ×1e4 (ночной разрыв в первом баре дня остаётся)."""
    b = pd.read_parquet(spec.BARS / f"{tk}.parquet", columns=["begin", "close"])
    b = b[b["begin"] < spec.CUTS[scope] + pd.Timedelta(days=1)].sort_values("begin").reset_index(drop=True)
    b["date"] = b["begin"].dt.normalize()
    b["r"] = np.log(b["close"] / b["close"].shift(1)) * SCALE
    b = b.dropna(subset=["r"]).reset_index(drop=True)
    b["bad"] = b["r"].abs() > ARTEFACT  # единственный такой бар в dev: IRAO 2015-01-20 (+47 044 б.п.); возвращается 0, не удаляется
    b.loc[b["bad"], "r"] = 0.0
    return b


def persistence(p) -> float:
    return float(p["alpha[1]"] + p["gamma[1]"] / 2.0 + p["beta[1]"])


def sigma2_next(p, r_n, s2_n):
    """σ²_{N+1} = ω + (α + γ·1[r_N<0]) r_N² + β σ²_N (векторно)."""
    r_n = np.asarray(r_n, dtype=float)
    return p["omega"] + (p["alpha[1]"] + p["gamma[1]"] * (r_n < 0)) * r_n ** 2 + p["beta[1]"] * np.asarray(s2_n, dtype=float)


def forecast_h(p, s2_next, nhat, h: int):
    """Σ_{j=(h−1)n̂+1}^{h·n̂} E σ²_{N+j} в единицах r² (до деления на SCALE²).

    π < 1: V + π^{j−1}(σ²_{N+1} − V). π = 1 (граница IGARCH, допустима в arch): σ²_{N+1} + (j−1)ω — линейный предел."""
    pi, n = persistence(p), np.asarray(nhat, dtype=float)
    s = np.asarray(s2_next, dtype=float)
    a, b = (h - 1) * n, h * n
    if abs(1.0 - pi) < 1e-9:
        return n * s + p["omega"] * n * (a + b - 1.0) / 2.0
    v = p["omega"] / (1.0 - pi)
    return n * v + (pi ** a - pi ** b) / (1.0 - pi) * (s - v)


def _model(r):
    from arch import arch_model
    return arch_model(r, mean="Zero", vol="GARCH", p=1, o=1, q=1, dist="normal")


def fit_params(r_train):
    """(params Series, ok): ok — сошлась, ω > 0, неотрицательные коэффициенты, π < 1."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = _model(r_train).fit(disp="off", options={"maxiter": 500})
        p = res.params
        ok = (res.convergence_flag == 0 and np.isfinite(p.values).all() and p["omega"] > 0
              and p["alpha[1]"] >= -1e-8 and p["alpha[1]"] + p["gamma[1]"] >= -1e-8 and p["beta[1]"] >= -1e-8
              and persistence(p) <= 1.0 + 1e-6)  # ограничения arch для GJR: α >= 0, α+γ >= 0, β >= 0, π <= 1
        return p, bool(ok)
    except Exception:  # noqa: BLE001 — отказ подгонки учитывается флагом, шаг берёт прежние параметры
        return None, False


def filtered_s2(r_all, p) -> np.ndarray:
    return np.asarray(_model(r_all).fix(p).conditional_volatility, dtype=float) ** 2


def day_ends(dates: pd.Series) -> pd.DataFrame:
    """Для каждой даты: позиция последнего бара и число баров, n̂ = медиана 5 последних сессий (включая день t)."""
    g = pd.DataFrame({"date": dates.values, "i": np.arange(len(dates))}).groupby("date")["i"].agg(["last", "size"])
    g["nhat"] = g["size"].rolling(spec.NHAT_SESSIONS, min_periods=spec.NHAT_SESSIONS).median()
    return g


def run_ticker(tk: str, scope: str, steps=None):
    """Строки (date, ticker, step, f1, f5, f22, f_now) для дат лет steps + строки флагов шагов."""
    steps = steps or spec.STEPS[scope]
    b = load_bars(tk, scope)
    ends, rows, flags, last_ok = day_ends(b["date"]), [], [], None
    for Y in steps:
        tr = b.loc[b["date"] <= pd.Timestamp(Y - 1, 12, 31), "r"].values
        p, ok = fit_params(tr)
        flags.append({"ticker": tk, "step": Y, "ok": int(ok), "pi": persistence(p) if p is not None else np.nan,
                      "artefact_bars_in_fit": int(b.loc[b["date"] <= pd.Timestamp(Y - 1, 12, 31), "bad"].sum())})
        if ok:
            last_ok = p
        if last_ok is None:
            raise RuntimeError(f"{tk} шаг {Y}: нет сошедшихся параметров")
        sub = b[b["date"] <= pd.Timestamp(Y, 12, 31)]
        s2 = filtered_s2(sub["r"].values, last_ok)
        e = ends[(ends.index.year == Y) & ends["nhat"].notna()]
        n = e["last"].values
        nxt = sigma2_next(last_ok, sub["r"].values[n], s2[n])
        out = pd.DataFrame({"date": e.index, "ticker": tk, "step": Y})
        for h in spec.HORIZONS:
            out[f"f{h}"] = forecast_h(last_ok, nxt, e["nhat"].values, h) / SCALE ** 2
        out["f_now"] = pd.Series(s2).groupby(sub["date"].values).sum().reindex(e.index).values / SCALE ** 2
        rows.append(out)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(flags)
