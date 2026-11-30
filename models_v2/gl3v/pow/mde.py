"""Мощность одностороннего DM «alt лучше base» на ряде x_t разностей потерь по датам; чистая статистика, без данных.

Два правила решения (обе — как в боевом коде, функции берутся оттуда, не дублируются):
- `r1` — R1 гибрида (STAT_CARD, `stat.core.dm_from_d`): лаг Ньюи–Уэста h − 1 + ⌈4(T/100)^{2/9}⌉, ядро Бартлетта, поправка HLN,
  референс — Стьюдент с T − 1 степенью свободы; критическое значение статистики до HLN — c / f, f — множитель HLN;
- `nw` — R2 LightGBM и A5 XGBoost (`common.stats.dm`, ветка `nw`): лаг max(h − 1, 1), γ с ddof = 1, референс N(0,1).
- `iid` — лаг 0 и N(0,1): контроль известного ответа.

Определения (α = 0,10 односторонне):
- SE = √(LRV / T) — HAC-ошибка среднего ряда x;
- MDE(мощность 0,5) = c·SE / f; MDE(мощность 0,8) = (c + z_{0,8})·SE / f — сдвиг нормированной статистики; c — критическое значение
  правила, z_{0,8} = 0,8416; нормальное приближение для смещённой статистики;
- n_eff = T·γ0 / LRV — число независимых наблюдений, эквивалентное по точности (γ0 — дисперсия ряда в тех же определениях, что LRV при лаге 0).
SE оценён по самому ряду пары (post hoc, при том же дифференциале), поэтому MDE — свойство пары на dev, а не априорная мощность.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats as sps

from ..common import stats
from ..stat import core as scard

ALPHA = 0.10
POWERS = (0.5, 0.8)
RULES = ("r1", "nw", "iid")
WIN_2020 = (np.datetime64("2020-02-01"), np.datetime64("2020-04-30"))   # календарная весна 2020: даты прогноза


def lag_for_rule(rule: str, T: int, h: int) -> int:
    """Лаг HAC по правилу решения; единственное место, где он выбирается."""
    if rule == "r1":
        return scard.lag_of(T, h)
    if rule == "nw":
        return stats.lag_for(h)
    if rule == "iid":
        return 0
    raise ValueError(f"правило {rule!r}: допустимы {RULES}")


def lrv_for_rule(rule: str, x: np.ndarray, lag: int) -> tuple[float, float]:
    """(LRV, γ0) ряда x в определениях правила: `r1` — γ с делителем T (STAT_CARD), `nw`/`iid` — ddof = 1 (`common.stats._lrv`)."""
    x = np.asarray(x, dtype=float)
    if rule == "r1":
        return scard.nw_lrv(x, lag), scard.nw_lrv(x, 0)
    return stats._lrv(x, lag), stats._lrv(x, 0)


def crit_and_factor(rule: str, T: int, h: int) -> tuple[float, float]:
    """(c, f): статистика теста = (mean/SE)·f сравнивается с c; `r1` — Стьюдент(T−1) и HLN, иначе N(0,1) и f = 1."""
    if rule == "r1":
        return float(sps.t.ppf(1 - ALPHA, T - 1)), scard.hln_factor(T, h)
    return float(sps.norm.ppf(1 - ALPHA)), 1.0


def pass_prob(effect: float, se: float, c: float, f: float) -> float:
    """Вероятность p1 < α при истинном среднем `effect` (в единицах x) и ошибке `se`: Φ(effect·f/se − c)."""
    return float(sps.norm.cdf(effect * f / se - c))


def analyse(x: np.ndarray, dates: np.ndarray, h: int, rule: str, lag: int | None = None) -> dict:
    """Все показатели мощности ряда x (по датам `dates`, по возрастанию). `lag` — только для проверки чувствительности; по умолчанию — правило."""
    x = np.asarray(x, dtype=float)
    T = len(x)
    lg = lag_for_rule(rule, T, h) if lag is None else lag
    lrv, g0 = lrv_for_rule(rule, x, lg)
    if not lrv > 0:
        raise ValueError("ряд разностей вырожден (LRV ≤ 0): ряды тождественны, мощность не определена")
    se = math.sqrt(lrv / T)
    c, f = crit_and_factor(rule, T, h)
    mean = float(x.mean())
    t = mean / se * f
    p1 = float(sps.t.sf(t, T - 1)) if rule == "r1" else float(sps.norm.sf(mean / se))
    z80 = float(sps.norm.ppf(0.8))
    xc = x - mean
    d64 = np.asarray(dates, dtype="datetime64[D]")
    win = (d64 >= WIN_2020[0]) & (d64 <= WIN_2020[1])
    ss = float(xc @ xc)
    return {"T": T, "lag": int(lg), "mean": mean, "sd": float(np.std(x, ddof=1)), "lrv": float(lrv), "se": se, "t": t, "p1": p1,
            "crit": c, "hln": f, "mde50": c * se / f, "mde80": (c + z80) * se / f, "n_eff": T * g0 / lrv if lrv > 0 else float("nan"),
            "share_2020": float(xc[win] @ xc[win]) / ss if ss > 0 else float("nan"), "dates_2020": int(win.sum()),
            "se_ratio_vs_lag0": se / math.sqrt(lrv_for_rule(rule, x, 0)[0] / T)}


def known_answer_failures(analyse_fn=analyse) -> list:
    """Известные ответы на синтетике; пустой список — всё верно. Мутант «лаг = 0 при h22» — подмена `core.lag_for_rule` (тест).

    1. iid, лаг 0: MDE(0,5) = z_{0,9}·σ/√n, MDE(0,8) = (z_{0,9} + z_{0,8})·σ/√n, n_eff = n (в пределах 1,5 %, ddof = 1).
    2. MA(h − 1) (суммы h подряд iid, перекрытие горизонта h = 22): истинная LRV = h²σ²; бартлеттовская LRV при лаге h − 1 = 21 даёт
       долю 2/3 + 1/(3h²) (известная смещённость ядра), лаг 0 — долю 1/h. SE при правильном лаге больше SE при лаге 0 в ≈ √(h·(2/3)) раза.
    """
    out = []
    rng = np.random.default_rng(7)
    n, sig = 40000, 1.7
    x = rng.normal(0.0, sig, n)
    dts = np.datetime64("2018-01-01") + np.arange(n)
    r = analyse_fn(x, dts, 1, "iid")
    z90, z80 = sps.norm.ppf(0.9), sps.norm.ppf(0.8)
    s = float(np.std(x, ddof=1))
    if abs(r["mde50"] - z90 * s / math.sqrt(n)) > 1e-12 * max(1.0, r["mde50"]):
        out.append("iid: MDE(0,5) ≠ z·σ/√n")
    if abs(r["mde80"] - (z90 + z80) * s / math.sqrt(n)) > 1e-12 * max(1.0, r["mde80"]):
        out.append("iid: MDE(0,8) ≠ (z + z0,8)·σ/√n")
    if abs(r["mde50"] / (z90 * sig / math.sqrt(n)) - 1) > 0.015:
        out.append("iid: MDE(0,5) далеко от истинного σ")
    if abs(r["n_eff"] / n - 1) > 1e-9:
        out.append("iid: n_eff ≠ n")
    h, m = 22, 60000
    e = rng.normal(0.0, 1.0, m + h - 1)
    ma = np.convolve(e, np.ones(h), mode="valid")                    # длина m, x_t = e_t + … + e_{t−h+1}
    d2 = np.datetime64("2018-01-01") + np.arange(len(ma))
    rr = analyse_fn(ma, d2, h, "nw")
    if rr["lag"] != 21:
        out.append(f"nw h22: лаг {rr['lag']} ≠ 21")
    ratio = rr["se"] / (math.sqrt(h) / math.sqrt(m))                 # SE лага 0 для MA ≈ σ_x/√m = √h/√m
    want = math.sqrt(h * (2 / 3 + 1 / (3 * h * h)))
    if abs(ratio / want - 1) > 0.06:
        out.append(f"nw h22: SE/SE(лаг 0) {ratio:.2f} вместо ≈ {want:.2f}")
    return out
