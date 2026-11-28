"""Строки текущей матрицы сравнений (Р4-STAT, п. 6): ряды гибрида, рекомендованные версии, расширенные модели; технический прогон модуля, не вывод по H1.

Гибрид на dev — ряд `T4.F.h<h>` (цикл 2); на full — резерв: при непринятых ступенях строка называется «резерв = <модель>» ((47)), в таблицы достижения целей не входит.
h = 1: ступень D1 принята на dev (C2H1_R1.csv), full не посчитан (ждёт листа Р4-H1) — на full ряда нет.
"""
from __future__ import annotations

from ..common.data import ROOT
from . import res as RES
from . import series as S

T4 = ROOT / "data/regen/gl3v/T4"
LGB22 = ROOT / "data/regen/gl3v/T3/T3c3.F3.full.h22.s0.parquet"  # full-файл версии T3c3.F3: в FIX_h22.json перечислен только dev-файл
OVERRIDE = {(22, "T3c3.F3", "KL0"): LGB22}


def reserve(h: int) -> tuple:
    """(id ряда, КЛ, модель) резерва h = 5, 22 — F цикла 4 (67), из `C4_CARD.md`."""
    return RES.reserve(h)


def reserve_frames(h: int, window: str) -> list:
    """Кадры резерва: версия манифеста FIX; full-файл версии, если в манифесте только dev (`OVERRIDE`)."""
    sid, kl, _ = reserve(h)
    over = OVERRIDE.get((h, sid, kl))
    return [S.read_frame(over)] if (over and window == "full") else S.version_frames(S.find_version(h, sid, kl), window)
BASES = (("HAR-J", "HAR-J"), ("XGBoost", "XGBoost"), ("LightGBM", "LightGBM"))
EXT = (("gjr", "GJR-GARCH (M7-GJRZ)"), ("lstm", "LSTM (M7)"), ("gru", "GRU (M7)"))


def hybrid(h: int, window: str) -> tuple:
    """(кадры гибрида, подпись по (47)); нет ряда — S.NoSeries."""
    if h == 1:
        if window == "dev":
            return [S.read_frame(T4 / "T4.F.h1.parquet")], "T4.F (ступень D1 принята на dev)"
        raise S.NoSeries("гибрид h = 1 на full не посчитан (бары M10 ≥ 2022, лист Р4-H1)")
    lab = reserve(h)[2]
    tail = "ступени не приняты; F цикла 4 ≡ B0" if window == "dev" else "ступени не приняты; в таблицы достижения целей не входит"
    return reserve_frames(h, window), f"резерв = {lab} ({tail})"


def base_version(h: int, model: str) -> dict:
    """Рекомендованная версия модели из `FIX_h<h>.json` (не `extra:`)."""
    got = [v for v in S.fix_versions(h) if v["model"] == model and v["recommended"] and not v["role"].startswith("extra")]
    if not got:
        raise S.NoSeries(f"FIX_h{h}: нет рекомендованной версии {model}")
    return got[0]


def comparisons(h: int, window: str) -> list:
    """Описания сравнений горизонта и окна: (семейство, подпись базы, функция загрузки кадров базы)."""
    out = []
    for key, model in BASES:
        v = base_version(h, model)
        out.append(("main", f"{model}: {v['series_id']} ({v['kl']}), рекомендованная версия FIX", lambda v=v: S.version_frames(v, window)))
    for key, lab in EXT:
        out.append(("extended", lab, lambda key=key: S.current(key, h)))
    out.append(("h1x", "гибрид V1 печатный (диссертация)", lambda: S.current("hyb", h)))
    return out
