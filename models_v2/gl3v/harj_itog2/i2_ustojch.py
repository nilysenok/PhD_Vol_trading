"""HARJ-ITOG2: устойчивость — ОБЕ строки, с фильтром и без фильтра («без фильтра» — вариант А: замена только ŷ ≤ 0 и не конечных, ряд `f_nof` движка). Для каждой строки — М17 full на трёх горизонтах и мера D шести чисел
(три full и три теста 2019). Без каждого года (9): full без года, тест 2019 НЕ меняется (отдельный прогон на обучении 2014–2017, год из full его не затрагивает — в том числе 2019). Без каждой бумаги (17): full — среднее
по 16, тест 2019 — тоже среднее по тем же 16 бумагам отдельного прогона (оценка по тикерам, прогнозы остальных не меняются). Бутстрап — метод образца (`harj22.bootm`: стационарный Политис–Романо по датам, блок 44,
seed 2811, B = 9999, без центровки); реплика одна на три горизонта (одно число дат и один seed → одни и те же выбранные даты), тест 2019 в бутстрапе — точка (год отдельного прогона не перевыбирается)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.harj22 import bootm
from models_v2.gl3v.harj_pod import pd_metr as PM

from . import i2_metr as M, i2_spec as S


def pick(fr: pd.DataFrame, flt: str) -> pd.DataFrame:
    """Ряд строки устойчивости: «с фильтром» — ряд проекта; «без фильтра» — прогноз без замен там, где ŷ > 0."""
    return fr.assign(f=fr["f_nof"]) if flt == S.FILTERS[1] else fr


def frames(Z: dict, flt: str) -> tuple:
    return {h: pick(Z[("full", h)], flt) for h in S.HORIZONS}, {h: pick(Z[("test", h)], flt) for h in S.HORIZONS}


def point(Fr: dict, Tr: dict) -> tuple:
    return {h: M.m17(Fr[h]) for h in S.HORIZONS}, {h: M.m17(Tr[h], years=[S.TEST_YEAR]) for h in S.HORIZONS}


def case_row(flt: str, kind: str, name: str, F: dict, T: dict) -> dict:
    dv = S.deviations(F, T)
    return {"фильтр": flt, "вид": kind, "исключено": name, **{f"F{h}": F[h] for h in S.HORIZONS}, **{f"T{h}": T[h] for h in S.HORIZONS},
            **{f"откл_F{h}_%": dv[("F", h)] for h in S.HORIZONS}, **{f"откл_T{h}_%": dv[("T", h)] for h in S.HORIZONS}, "D_%": S.dist(F, T)}


def exclusions(Fr: dict, Tr: dict, flt: str) -> tuple:
    """(таблица «без года», таблица «без бумаги») строки `flt`: М17 full ×3, тест 2019 ×3, отклонения и D."""
    L = {h: M.loss_table(Fr[h]) for h in S.HORIZONS}
    wy, wt = {h: M.without_year(L[h]) for h in S.HORIZONS}, {h: M.without_ticker(L[h]) for h in S.HORIZONS}
    _, T0 = point(Fr, Tr)
    Tt = {h: M.per_ticker(Tr[h], years=[S.TEST_YEAR]) for h in S.HORIZONS}
    years = [case_row(flt, "год", str(y), {h: wy[h][y] for h in S.HORIZONS}, T0) for y in S.YEARS]
    tick = [case_row(flt, "бумага", t, {h: wt[h][t] for h in S.HORIZONS}, {h: float(Tt[h].drop(t).mean()) for h in S.HORIZONS}) for t in S.TICKERS]
    return pd.DataFrame(years), pd.DataFrame(tick)


def le_counts(d: pd.Series) -> dict:
    """Сколько значений D не выше 2 / 3 / 5 % (допуск планки — как у движка) и всего."""
    return {**{f"D_не_выше_{b:g}%": int((d <= b + PM.EPS_BAND).sum()) for b in sorted(S.BANDS)}, "всего": int(len(d))}


def boot_values(Fr: dict, resample_fn=None) -> dict:
    """{h: М17* по B репликам}; число дат в трёх горизонтах одинаково (иначе реплики не парные — отказ)."""
    L = {h: M.loss_table(Fr[h]) for h in S.HORIZONS}
    if len({L[h]["date"].nunique() for h in S.HORIZONS}) != 1:
        raise ValueError("число дат по горизонтам различается: реплики бутстрапа не парные")
    return {h: bootm.m17_star(L[h], S.BOOT_H, S.BOOT_B, S.BOOT_SEED, resample_fn) for h in S.HORIZONS}


def boot_d(X: dict, T: dict) -> np.ndarray:
    """D каждой реплики: наибольшее по модулю из трёх отклонений М17* full и трёх отклонений точки теста 2019; невалидные (NaN) остаются NaN."""
    dev = np.stack([100.0 * (X[h] - S.FULL_GOAL[h]) / S.FULL_GOAL[h] for h in S.HORIZONS])
    t = max(abs(100.0 * (T[h] - S.TEST_GOAL[h]) / S.TEST_GOAL[h]) for h in S.HORIZONS)
    return np.maximum(np.abs(dev).max(axis=0), t)


def _q(v: np.ndarray) -> dict:
    return {f"p{k}": float(np.percentile(v, q)) for k, q in (("2_5", 2.5), ("10", 10), ("50", 50), ("90", 90), ("97_5", 97.5))}


def boot_table(Z: dict, resample_fn=None) -> pd.DataFrame:
    """По строке фильтра: М17* full h1, h5, h22 (интервалы, доля в коридоре ±5 %) и D (интервалы, доли реплик D ≤ 2 / 3 / 5 %); невалидные реплики не входят в доли."""
    rows = []
    for flt in S.FILTERS:
        Fr, Tr = frames(Z, flt)
        F0, T0 = point(Fr, Tr)
        X = boot_values(Fr, resample_fn)
        for h in S.HORIZONS:
            v = X[h][np.isfinite(X[h])]
            lo, hi = S.CORRIDOR[h]
            rows.append({"фильтр": flt, "величина": f"М17 full h{h}", "B": int(len(X[h])), "невалидных": int(len(X[h]) - len(v)), "точка": F0[h], **_q(v), "доля_в_коридоре_5%": float(np.mean((v >= lo) & (v <= hi)))})
        d = boot_d(X, T0)
        ok = d[np.isfinite(d)]
        rows.append({"фильтр": flt, "величина": "D, % (шесть чисел)", "B": int(len(d)), "невалидных": int(len(d) - len(ok)), "точка": S.dist(F0, T0), **_q(ok),
                     **{f"доля_D_не_выше_{b:g}%": float(np.mean(ok <= b + PM.EPS_BAND)) for b in sorted(S.BANDS)}})
    return pd.DataFrame(rows)
