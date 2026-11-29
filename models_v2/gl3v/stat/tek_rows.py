"""Строки текущей матрицы сравнений (Р4-STAT, п. 6): ряды гибрида, рекомендованные версии, расширенные модели; технический прогон модуля, не вывод по H1.

Гибрид h = 1 — `f_F` файла `T4C4K.full_h1` (D1 над B0 = L, dev и full; RASH Д-1: прежний `T4.F.h1` цикла 1 ≡ B0 под подписью «D1 принята» убран).
h = 5 — `f` файла `T4C7H5.ANC.full_h5` (C7 ANC: якорь w·ℓ над HAR-C + КЛ1, принят на dev, выпуск FIX R7, толкование (109)); резерв HAR-C остаётся справочной строкой, не каналом гибрида.
h = 22 — резерв: при непринятых ступенях строка называется «резерв = <модель>» ((47)), в таблицы достижения целей не входит.
"""
from __future__ import annotations

import pandas as pd

from ..common.data import ROOT
from . import c7h5
from . import res as RES
from . import series as S

T4K = ROOT / "data/regen/gl3v/T4/T4C4K.full_h1.parquet"
C7H5 = c7h5.OUT
HYBRID_FULL = {1: (T4K, "f_F", "T4C4K.F: D1 над B0 = L (ступень D1 принята на dev цикла 2), ключи FIX"),
               5: (C7H5, "f", c7h5.LABEL)}  # h22 — резерв из карточки цикла 4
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


def read_hybrid_file(path, col: str) -> pd.DataFrame:
    d = pd.read_parquet(path, filters=[("date", "<=", pd.Timestamp(f"{S.LAST}-12-31"))])
    d = d.drop(columns=["f"]) if col != "f" and "f" in d.columns else d  # файл с двумя рядами (f — гибрид, f_B0 — резерв): берётся только названный
    out = d.rename(columns={col: "f"})[["date", "ticker", "rv", "f"]].copy()
    out["date"] = pd.to_datetime(out["date"])
    return out[out["date"].dt.year.between(2017, S.LAST)].reset_index(drop=True)


def hybrid(h: int, window: str) -> tuple:
    """(кадры гибрида, подпись по (47)); нет ряда — S.NoSeries. Единственное место определения ряда гибрида (общее с `final_rows`)."""
    if h in HYBRID_FULL:
        path, col, sig = HYBRID_FULL[h]
        return [read_hybrid_file(path, col)], sig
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
