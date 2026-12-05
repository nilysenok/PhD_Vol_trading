"""Сверка X-017: списки задетых пар (бумага, день t, горизонт) из `gl3-v-harj` (файлы вне git: `data/regen/gl3v/XGBTIK/harj/`) и исключение этих пар из ОБУЧЕНИЯ.

Пара — строка своей бумаги с датой прогноза t (столбец `дата_t`) и горизонтом h; пара с двумя причинами в списке — две строки, пара одна (множество). Исключение:
только из масок обучения (`tune_train`, `final_train`); маски валидации (`tune_val`) и прогноза (`test`) не меняются. Пары чужих бумаг и чужих горизонтов строк не затрагивают.
Чистые функции; файлы читает только `load`.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .consts import DIR, LAST_DATE

LISTS = {"PARY": DIR / "harj" / "PARY.csv", "PARY5": DIR / "harj" / "PARY_5SKACHKOV.csv"}
TICKER, DATE_T, DATE_TP, HORIZON = "бумага", "дата_t", "дата_цели", "горизонт"


def read_rows(path: Path) -> list:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load(path: Path) -> frozenset:
    """Множество пар {(бумага, 'ГГГГ-ММ-ДД' дня t, h)}; цели позже 31.12.2025 в списке недопустимы (ValueError)."""
    pairs = set()
    for r in read_rows(path):
        if pd.Timestamp(r[DATE_TP]) > LAST_DATE:
            raise ValueError(f"цель пары после {LAST_DATE.date()}: {r}")
        pairs.add((r[TICKER], r[DATE_T], int(r[HORIZON])))
    return frozenset(pairs)


def pairs_of(name: str) -> frozenset:
    return load(LISTS[name])


def digest(pairs) -> str:
    """sha256 множества пар (порядок строк файла и дубликаты значения не имеют): часть ключа ячейки."""
    return hashlib.sha256("\n".join(f"{t},{d},{h}" for t, d, h in sorted(pairs)).encode()).hexdigest()


def tickers(pairs) -> tuple:
    """Бумаги, у которых есть задетые пары."""
    return tuple(sorted({t for t, _, _ in pairs}))


def exclusion(df: pd.DataFrame, h: int, pairs) -> np.ndarray:
    """Булева маска строк df (столбцы ticker, date): (бумага, дата t) есть в списке с горизонтом h."""
    keys = {(t, d) for t, d, hh in pairs if hh == h}
    day = df["date"].dt.strftime("%Y-%m-%d").to_numpy()
    return np.fromiter(((t, d) in keys for t, d in zip(df["ticker"].to_numpy(), day)), dtype=bool, count=len(df))


def train_masks(df: pd.DataFrame, h: int, m: dict, pairs) -> dict:
    """Маски окон с исключением: tune_train и final_train без задетых пар; tune_val и test — те же объекты, что в m."""
    ex = exclusion(df, h, pairs)
    return {**m, "tune_train": m["tune_train"] & ~ex, "final_train": m["final_train"] & ~ex}


def check_targets(panel: pd.DataFrame, path: Path) -> list:
    """Сверка списка с матрицей: для каждой строки списка дата цели матрицы (tp{h} строки бумаги в день t) = `дата_цели`.

    Возвращает расхождения [(строка списка, что в матрице)]; пара без строки в матрице — тоже расхождение."""
    bad, idx = [], panel.set_index(["ticker", "date"])
    for r in read_rows(path):
        h, key = int(r[HORIZON]), (r[TICKER], pd.Timestamp(r[DATE_T]))
        tp = idx[f"tp{h}"].get(key, pd.NaT) if key in idx.index else None
        if tp is None or pd.isna(tp) or tp.strftime("%Y-%m-%d") != r[DATE_TP]:
            bad.append((r, None if tp is None else str(tp)))
    return bad
