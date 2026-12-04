"""HARJ-ITOG2: строки сравнения таблицы устойчивости — ТЕМ ЖЕ методом, что для базовой K11.Jl15 (`i2_ustojch`): те же исключения (9 лет, 17 бумаг; тест 2019 пересчитывается по тем же 16 бумагам), тот же бутстрап
(`harj22.bootm`, блок 44, seed 2811, B = 9999, реплика общая для трёх горизонтов), та же мера D шести чисел. Каждая версия считается на СВОИХ рядах.
У версий без отдельного прогона теста 2019 (точные версии) D — наибольшее по модулю из ТРЁХ отклонений full и с D шести чисел других строк несравнима; справочно считается D со строками 2019 общего ряда (как в разделе 7).
Строка — версия × вариант фильтра: «с фильтром», «без фильтра» (вариант А, ряд `f_nof`; только где есть фильтр корневой/степенной формы), «ряд как есть» (у версии нет `f_nof`: логарифмы или готовые ряды)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.harj22 import bootm

from . import i2_metr as M, i2_spec as S, i2_ustojch as U

AS_IS = "ряд как есть"
BANDS = sorted(S.BANDS)
BASE_KEY = S.SEL_ID


def d_full(F: dict) -> float:
    """D по трём числам full (наибольшее по модулю из трёх отклонений)."""
    return max(abs(100.0 * (F[h] - S.FULL_GOAL[h]) / S.FULL_GOAL[h]) for h in S.HORIZONS)


def d_of(F: dict, T) -> float:
    return S.dist(F, T) if T is not None else d_full(F)


def frames(Z: dict, flt: str) -> tuple:
    """(full, test | None) строки `flt`: у версии без теста 2019 второй элемент None."""
    Fr = {h: U.pick(Z[("full", h)], flt) for h in S.HORIZONS}
    return Fr, ({h: U.pick(Z[("test", h)], flt) for h in S.HORIZONS} if ("test", S.HORIZONS[0]) in Z else None)


def filters(Z: dict) -> tuple:
    """Строки фильтра версии: обе — если в рядах есть `f_nof`, иначе одна «ряд как есть»."""
    return S.FILTERS if "f_nof" in Z[("full", S.HORIZONS[0])].columns else (AS_IS,)


def exclusions(Fr: dict, Tr, flt: str) -> tuple:
    """(без года, без бумаги): с тестом 2019 — как у базовой (`i2_ustojch.exclusions`); без него — D по трём full."""
    if Tr is not None:
        return U.exclusions(Fr, Tr, flt)
    L = {h: M.loss_table(Fr[h]) for h in S.HORIZONS}
    wy, wt = {h: M.without_year(L[h]) for h in S.HORIZONS}, {h: M.without_ticker(L[h]) for h in S.HORIZONS}

    def rows(kind, names, W):
        return pd.DataFrame([{"фильтр": flt, "вид": kind, "исключено": str(k), **{f"F{h}": W[h][k] for h in S.HORIZONS}, "D_%": d_full({h: W[h][k] for h in S.HORIZONS})} for k in names])

    return rows("год", S.YEARS, wy), rows("бумага", S.TICKERS, wt)


def boot_x(Fr: dict) -> dict:
    """{h: М17* по B репликам}: метод и seed базовой; число дат по горизонтам равно (иначе реплики не парные — отказ)."""
    L = {h: M.loss_table(Fr[h]) for h in S.HORIZONS}
    if len({L[h]["date"].nunique() for h in S.HORIZONS}) != 1:
        raise ValueError("число дат по горизонтам различается: реплики бутстрапа не парные")
    return {h: bootm.m17_star(L[h], S.BOOT_H, S.BOOT_B, S.BOOT_SEED) for h in S.HORIZONS}


def boot_d(X: dict, T0) -> np.ndarray:
    if T0 is not None:
        return U.boot_d(X, T0)
    return np.abs(np.stack([100.0 * (X[h] - S.FULL_GOAL[h]) / S.FULL_GOAL[h] for h in S.HORIZONS])).max(axis=0)


def boot_cols(Fr: dict, T0) -> dict:
    X = boot_x(Fr)
    d = boot_d(X, T0)
    ok = d[np.isfinite(d)]
    out = {"буст_B": int(len(d)), "буст_невалидных": int(len(d) - len(ok))}
    for h in S.HORIZONS:
        v = X[h][np.isfinite(X[h])]
        out[f"буст_F{h}_p10"], out[f"буст_F{h}_p90"] = float(np.percentile(v, 10)), float(np.percentile(v, 90))
    out.update({f"буст_доля_D_не_выше_{b:g}%": float(np.mean(ok <= b + U.PM.EPS_BAND)) for b in BANDS})
    return out


def count_cols(prefix: str, d: pd.DataFrame) -> dict:
    c = U.le_counts(d["D_%"])
    out = {f"{prefix}_D_не_выше_{b:g}%": c[f"D_не_выше_{b:g}%"] for b in BANDS}
    out[f"{prefix}_всего"] = c["всего"]
    for h in S.HORIZONS:
        out[f"{prefix}_F{h}_мин"], out[f"{prefix}_F{h}_макс"] = float(d[f"F{h}"].min()), float(d[f"F{h}"].max())
    return out


def point_cols(F: dict, T) -> dict:
    out = {f"F{h}": F[h] for h in S.HORIZONS} | {f"откл_F{h}_%": 100.0 * (F[h] / S.FULL_GOAL[h] - 1.0) for h in S.HORIZONS}
    for h in S.HORIZONS:
        out[f"T{h}"] = float("nan") if T is None else T[h]
        out[f"откл_T{h}_%"] = float("nan") if T is None else 100.0 * (T[h] / S.TEST_GOAL[h] - 1.0)
    return out


def version_row(vid: str, label: str, role: str, Z: dict, flt: str) -> dict:
    """Одна строка: точка, D, исключения (год, бумага), бутстрап — на рядах Z этой версии."""
    Fr, Tr = frames(Z, flt)
    F = {h: M.m17(Fr[h]) for h in S.HORIZONS}
    T = {h: M.m17(Tr[h], years=[S.TEST_YEAR]) for h in S.HORIZONS} if Tr is not None else None
    y, t = exclusions(Fr, Tr, flt)
    ref = d_of(F, {h: M.m17(Fr[h], years=[S.TEST_YEAR]) for h in S.HORIZONS}) if T is None else float("nan")  # справочно: строки 2019 общего ряда
    return {"версия": label, "id": vid, "роль": role, "фильтр": flt, "D_основа": "шесть чисел" if T is not None else "три числа full (с остальными строками несравнима)", **point_cols(F, T),
            "D_%": d_of(F, T), "D_справочно_со_строками_2019_общего_ряда_%": ref, **count_cols("год", y), **count_cols("бумага", t), **boot_cols(Fr, T)}


def table(Zs: dict, base_Z: dict) -> pd.DataFrame:
    """Таблица сравнения: базовая K11.Jl15 первой, далее версии `Zs` ({ключ: {'Z', 'meta'}}); каждая — на своих рядах."""
    rows = []
    for flt in filters(base_Z):
        rows.append(version_row(BASE_KEY, "базовая HAR-J (решение владельца 04.12.2026)", "базовая", base_Z, flt))
    for key, v in Zs.items():
        vid, label, role = v["meta"]
        Z = v["Z"]
        rows += [version_row(vid, label, role, Z, flt) for flt in filters(Z)]
    return pd.DataFrame(rows)
