"""Опора новой HAR-J на строках пар панели: каждая строка берёт опору и признаки ТОЛЬКО из своей строки файла (ключ бумага + дата), с проверками.

Проверки: ключи найдены и уникальны; `tp` и `rv` строки файла равны `tp` и `y` пары (сдвиг опоры на строку ловится); у строк с `f` последняя дата обучения оценки `t_max`
и последняя дата её цели `tp_max` раньше даты прогноза (внутривыборочная опора ловится); даты не позже предела блока. Опору сам код не пересчитывает.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_nh22 import spec as S

COLS = ["ticker", "date", "tp", "rv", "f", *S.P_SRC, "t_max", "tp_max"]


class SupportError(Exception):
    """Опора строки не прошла проверку (заглядывание, сдвиг, ключи, предел дат)."""


@dataclass(frozen=True)
class Support:
    has: np.ndarray  # у строки пары есть опора
    lnf: np.ndarray  # ln f (0 где опоры нет — не используется)
    Pm: np.ndarray  # n × 7: ln f и части (NaN где опоры нет)


def check_file(df: pd.DataFrame, limit: pd.Timestamp = S.LIMIT) -> None:
    """PIT и предел дат на строках файла опоры."""
    if df.duplicated(["ticker", "date"]).any():
        raise SupportError("дубли ключей в файле опоры")
    if pd.to_datetime(df["date"]).max() > limit or pd.to_datetime(df["tp"]).max() > limit:
        raise SupportError(f"дата или цель позже {limit.date()}")
    d = df[df["f"].notna()]
    if d["t_max"].isna().any() or d["tp_max"].isna().any():
        raise SupportError("у строки с опорой нет t_max / tp_max")
    if (d["t_max"] >= d["date"]).any() or (d["tp_max"] >= d["date"]).any():
        raise SupportError("оценка опоры видела дату или цель не раньше даты прогноза (внутривыборочная опора)")
    if (d["f"] <= 0).any():
        raise SupportError("опора не положительна")


def read(path: Path = S.OPORA, until: pd.Timestamp = S.CUT_DEV) -> pd.DataFrame:
    """Файл опоры со строками date ≤ until (предикат при чтении)."""
    df = pd.read_parquet(path, columns=COLS, filters=[("date", "<=", until)])
    df["date"] = pd.to_datetime(df["date"])
    return df


def align(pr: pd.DataFrame, df: pd.DataFrame, limit: pd.Timestamp = S.LIMIT) -> Support:
    """Опора и части на строках пар `pr` (столбцы ticker, date, tp, y) из строк файла `df`."""
    check_file(df, limit)
    pos = pd.MultiIndex.from_frame(df[["ticker", "date"]]).get_indexer(pd.MultiIndex.from_arrays([pr["ticker"], pr["date"]]))
    if (pos < 0).any():
        raise SupportError(f"{int((pos < 0).sum())} строк пар без строки в файле опоры")
    d = df.iloc[pos].reset_index(drop=True)
    if not (d["tp"].to_numpy() == pr["tp"].to_numpy()).all() or not np.allclose(d["rv"].to_numpy(float), pr["y"].to_numpy(float), rtol=1e-12):
        raise SupportError("tp или rv строки файла опоры не равны tp или y пары: опора сдвинута или от другой строки")
    has = d["f"].notna().to_numpy()
    f = d["f"].to_numpy(float)
    Pm = np.column_stack([np.log(np.where(has, f, 1.0))] + [d[c].to_numpy(float) for c in S.P_SRC])
    Pm[~has] = np.nan
    return Support(has, np.where(has, np.log(np.where(has, f, 1.0)), 0.0), Pm)


def load(pr: pd.DataFrame, path: Path = S.OPORA, until: pd.Timestamp = S.CUT_DEV) -> Support:
    return align(pr, read(path, until))
