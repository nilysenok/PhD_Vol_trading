"""Строки текущей матрицы сравнений (Р4-STAT, п. 6): ряды гибрида, рекомендованные версии, расширенные модели; технический прогон модуля, не вывод по H1.

Гибрид на dev — ряд `T4.F.h<h>` (цикл 2); на full — резерв: при непринятых ступенях строка называется «резерв = <модель>» ((47)), в таблицы достижения целей не входит.
h = 1: ступень D1 принята на dev (C2H1_R1.csv), full не посчитан (ждёт листа Р4-H1) — на full ряда нет.
"""
from __future__ import annotations

from ..common.data import ROOT
from . import series as S

T4 = ROOT / "data/regen/gl3v/T4"
RESERVE = {5: ("T1-C3B-HARC-F", "KL1", "HAR-C"), 22: ("T1-FULL-FINAL", "KL0", "HAR-J FINAL")}  # F ≡ H (SVOD.md, C2_FULL.csv, C2H22_FULL.csv)
BASES = (("HAR-J", "HAR-J"), ("XGBoost", "XGBoost"), ("LightGBM", "LightGBM"))
EXT = (("gjr", "GJR-GARCH (M7-GJRZ)"), ("lstm", "LSTM (M7)"), ("gru", "GRU (M7)"))


def hybrid(h: int, window: str) -> tuple:
    """(кадры гибрида, подпись по (47)); нет ряда — S.NoSeries."""
    if window == "dev":
        sig = "T4.F (ступень D1 принята на dev)" if h == 1 else f"резерв = {RESERVE[h][2]} (ступени не приняты; ряд T4.F ≡ резерв на dev)"
        return [S.read_frame(T4 / f"T4.F.h{h}.parquet")], sig
    if h == 1:
        raise S.NoSeries("гибрид h = 1 на full не посчитан (бары M10 ≥ 2022, лист Р4-H1)")
    sid, kl, lab = RESERVE[h]
    return S.version_frames(S.find_version(h, sid, kl), "full"), f"резерв = {lab} (ступени не приняты; в таблицы достижения целей не входит)"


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
