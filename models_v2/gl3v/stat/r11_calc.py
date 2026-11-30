"""Р8-STAT (Ж-324 п. 5, 8; толкование (131)): чистые функции значимости R11 на окне 2022–2025 — без данных и без записи файлов.

Объявлено до счёта (`STAT/GATES_STAT11.md`):
- блочный бутстрап p на окне 2022–2025: стационарный совместный по датам (`stat.boot`), средняя длина блока — `boot.mean_block(h)` = max(22, 2h) сессий (блоки по горизонту h), B = `boot.B_MAIN`, seed = `boot.SEED`;
  p — центрированное среднее D_t, одностороннее «гибрид лучше» (как `final_stat.boot_p_ci`: при том же блоке и seed числа совпадают побитно);
- MDE окна — `pow.mde` (правило `r1` = DM из `stat.core`: лаг, HLN, Стьюдент T − 1): MDE(0,5) = c·SE/f, MDE(0,8) = (c + z_0,8)·SE/f, α = 0,05 односторонне (как порог статуса); третье число — MDE(0,8) при α/m
  (худший случай Холма для семейства из m гипотез); проценты — от М17 базы окна;
- новое семейство «сильнейшие модели главы вне четырёх основных» — m = 8 (HAR-C h5, h22; GRU, LSTM × 3 h), Холм внутри семейства, не вместе с основным.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats as sps

from ..common import m17, stats as CS
from ..pow import mde as PM
from . import boot, core
from . import final_stat as FS

ALPHA = 0.05
NEW_M = 8  # HAR-C h5, h22 (2) + GRU, LSTM × h1, h5, h22 (6)
STRESS = (pd.Timestamp("2020-02-01"), pd.Timestamp("2020-04-30"))  # даты прогноза; изученный период, не отложенная выборка (Ж-324 п. 3)
CHUNK = 500


def boot_block(h: int) -> int:
    """Средняя длина блока бутстрапа окна 2022–2025: по горизонту, одно определение с `stat.boot`."""
    return boot.mean_block(h)


def holm_new(p) -> np.ndarray:
    """Холм нового семейства: m = объявленное число гипотез семейства (8), только свои p; больше m — ошибка."""
    p = np.asarray(p, dtype=float)
    if len(p) > NEW_M:
        raise ValueError(f"в новом семействе объявлено {NEW_M} гипотез, передано {len(p)}")
    return CS.holm(p, NEW_M)


def boot_p(L: pd.DataFrame, h: int, B: int = boot.B_MAIN, seed: int = boot.SEED, block: int | None = None) -> float:
    """p блочного бутстрапа (центрированное D̄, одностороннее «a лучше b») на таблице потерь пары; block по умолчанию — `boot_block(h)`; block = 1 — без блоков (контроль)."""
    _, _, _, D = boot.wide(L)
    T, blk = len(D), (boot_block(h) if block is None else int(block))
    rng, obs = np.random.default_rng(seed), float(D.mean())
    hit = tot = 0
    for s in range(0, B, CHUNK):
        c = min(CHUNK, B - s)
        idx = boot.stationary_indices(T, blk, c, rng)
        W = np.stack([np.bincount(row, minlength=T) for row in idx]).astype(float)
        hit += int(np.sum((W @ D) / T - obs >= obs))
        tot += c
    return (1.0 + hit) / (tot + 1.0)


def mde_alpha(x: np.ndarray, dates: np.ndarray, h: int, alpha: float) -> dict:
    """MDE(0,5), MDE(0,8) ряда x_t = T·D_t (в единицах М17) при одностороннем α: те же lag / LRV / HLN, что `pow.mde.analyse` (правило `r1`); α = 0,10 даёт числа `pow.mde.analyse`."""
    x = np.asarray(x, dtype=float)
    T = len(x)
    lag = PM.lag_for_rule("r1", T, h)
    lrv, _ = PM.lrv_for_rule("r1", x, lag)
    if not lrv > 0:
        return {"T": T, "se": float("nan"), "mde50": float("nan"), "mde80": float("nan")}
    se = math.sqrt(lrv / T)
    f = PM.crit_and_factor("r1", T, h)[1]
    c, z80 = float(sps.t.ppf(1 - alpha, T - 1)), float(sps.norm.ppf(0.8))
    return {"T": T, "se": se, "mde50": c * se / f, "mde80": (c + z80) * se / f}


def mde_pct(Lw: pd.DataFrame, h: int, m17_base: float, m: int = 1, alpha: float = ALPHA) -> dict:
    """MDE окна в % М17 базы: при α (0,5 и 0,8) и MDE(0,8) при α/m (Холм, худший случай); m — число гипотез семейства."""
    D = core.d_series(Lw)
    x, dates = D.to_numpy() * len(D), D.index.to_numpy()
    a, hm = mde_alpha(x, dates, h, alpha), mde_alpha(x, dates, h, alpha / m)
    pct = lambda v: 100.0 * v / m17_base  # noqa: E731
    return {"mde50_pct": pct(a["mde50"]), "mde80_pct": pct(a["mde80"]), "mde80_holm_pct": pct(hm["mde80"]), "se_pct": pct(a["se"]), "T_oos": a["T"]}


def power_note(delta: float, mde50: float, mde80: float, p_holm: float) -> str:
    """Что значит p Холма окна: недостаток мощности или отсутствие эффекта. delta — Δ, % (плюс — гибрид лучше), mde — в %."""
    if p_holm < ALPHA:
        return "значимо на окне"
    if not all(map(math.isfinite, (delta, mde50, mde80))):
        return "мощность не определена"
    if delta <= 0:
        return "оценка эффекта не в пользу гибрида (Δ ≤ 0): мощность не причина"
    if delta < mde50:
        return "эффект ниже MDE(0,5) окна: незначимость — недостаток мощности"
    if delta < mde80:
        return "эффект между MDE(0,5) и MDE(0,8): мощности недостаточно для уверенного вывода"
    return "эффект не ниже MDE(0,8): незначимость — следствие поправки Холма"


def below_mde(delta: float, mde50: float) -> bool:
    """Пометка «эффект ниже MDE окна»: оценка Δ меньше MDE(0,5) (при Δ ≤ 0 эффекта в пользу гибрида нет — пометка не ставится)."""
    return bool(math.isfinite(delta) and math.isfinite(mde50) and 0 < delta < mde50)


def stress_delta(L: pd.DataFrame) -> float:
    """Δ, % (плюс — a лучше b) на датах прогноза 2020-02…04: М17 по бумагам внутри отрезка; справочно, изученный период; нет полного набора бумаг — NaN."""
    sub = L[(L["date"] >= STRESS[0]) & (L["date"] <= STRESS[1])]
    if sub.empty or sub["ticker"].nunique() != m17.N_TICKERS:
        return float("nan")
    q = m17.m17(m17.per_ticker(sub, ["a", "b"], sorted(sub["year"].unique())))
    return 100.0 * (1.0 - float(q["a"]) / float(q["b"]))


def oos_extras(L: pd.DataFrame, Lw: pd.DataFrame, h: int, st: dict, m: int) -> dict:
    """Добавки окна 2022–2025 к `r10_oos.oos_stat`: p бутстрапа (блок по h), MDE, пометка мощности (до Холма — p Холма подставляет вызывающий) и стресс 2020 по полной таблице L."""
    return {"p_boot": boot_p(Lw, h), "stress_pct": stress_delta(L)} | mde_pct(Lw, h, st["m17_base"], m)


def status_oos(p_holm: float, p_boot: float) -> str:
    """Статус окна 2022–2025 тем же критерием (45), что на full: оба p < 0,05 — подтверждена; один — частично (доказательство, критерии не меняются)."""
    return FS.status_of(p_holm, p_boot)


def confirmed_both(full_status: str, p_holm_oos: float) -> bool:
    """«Подтверждена» на слайде: подтверждена на full и p Холма окна 2022–2025 < 0,05 (иначе — «на full; на 2022–2025 не подтверждена»)."""
    return full_status.startswith(FS.STATUS[2]) and p_holm_oos == p_holm_oos and p_holm_oos < ALPHA
