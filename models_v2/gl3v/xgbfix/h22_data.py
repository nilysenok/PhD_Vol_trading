"""Лист H22: загрузка рядов версий h22 функциями проекта и окна. Только чтение; строки с датой прогноза после 31.12.2025 не читаются (`stat/series.read_frame`).

Окна: osn — full основное (даты прогноза 2017–2025, как в выпуске R14); strict — дата цели t⁺ ≤ 31.12.2025 (t⁺ — дата h-й следующей строки бумаги, как в панели
`common/data._add_targets`; у последних h строк бумаги t⁺ позже конца ряда, т.е. в 2026); nowk — без строк с датой прогноза в субботу и воскресенье (как `m17_extra`).
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd

from ..common.m17_table import _own_L
from ..stat import series as S

H = 22
CUT_STRICT = pd.Timestamp("2025-12-31")
VERSIONS = {"L6": ("UPR8.XG22.L6", "KL0"), "Kc": ("T2S4.Kc", "KL0"), "T2FULL": ("T2-FULL", "KL0"), "T2UKv": ("T2U.Kv", "KL0")}


def version(key: str) -> dict:
    """Запись версии из манифеста FIX_h22.json (живой манифест; файлы выпуска не правятся)."""
    return S.find_version(H, *VERSIONS[key])


def frames_of(key: str) -> list:
    """Кадры версии на full по зёрнам (S.version_frames); нет файлов — S.NoSeries."""
    return S.version_frames(version(key), "full")


def seed_ids(key: str) -> list:
    """Зёрна версии: из имён файлов full-окна манифеста (`…_s42…`); один файл без метки зерна — [None]."""
    v = version(key)
    fbw = (v.get("files_by_window") or {}).get("full")
    names = [grp[0] for grp in fbw] if fbw else [p for p in v["series"] if "/KAL/" not in p]
    ids = [int(m.group(1)) if (m := re.search(r"_s(\d+)\.", Path(p).name)) else None for p in names]
    return ids


def strict_keys(frame: pd.DataFrame, h: int = H, cut: pd.Timestamp = CUT_STRICT) -> pd.MultiIndex:
    """Ключи (дата, бумага) со строгим окном: t⁺ = дата строки бумаги через h позиций ≤ cut; без строки через h позиций (конец ряда) — исключены."""
    f = frame.sort_values(["ticker", "date"])
    tp = f.groupby("ticker")["date"].shift(-h)
    keep = f[tp.notna() & (tp <= cut)]
    return pd.MultiIndex.from_frame(keep[["date", "ticker"]])


def restrict(L: pd.DataFrame, keys: pd.MultiIndex) -> pd.DataFrame:
    return L[pd.MultiIndex.from_frame(L[["date", "ticker"]]).isin(keys)].reset_index(drop=True)


def no_weekend(L: pd.DataFrame) -> pd.DataFrame:
    """Без строк с датой прогноза в субботу и воскресенье (определение `m17_extra.extra_cols`)."""
    return L[L["date"].dt.dayofweek < 5].reset_index(drop=True)


def windows(frames: list) -> dict:
    """Таблицы потерь трёх окон по кадрам зёрен (потери зёрен усредняются, 61)."""
    L = _own_L(frames)
    return {"osn": L, "strict": restrict(L, strict_keys(frames[0])), "nowk": no_weekend(L)}


def seed_tables(frames: list) -> list:
    """Таблицы потерь отдельных зёрен (full основное)."""
    return [_own_L([f]) for f in frames]


def sha_inputs(key: str) -> dict:
    """sha256 файлов ряда версии (full-окно манифеста)."""
    v = version(key)
    return {p: hashlib.sha256((S.ROOT / p).read_bytes()).hexdigest() for p in v["series"] if (S.ROOT / p).exists()}
