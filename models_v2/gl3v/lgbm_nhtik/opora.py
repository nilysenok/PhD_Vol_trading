"""Опора новой HAR-J своей бумаги для обучения по тикерам: чтение готового файла `OPORA_h*.parquet` (не пересчитывается), выравнивание по ключу (бумага, дата), охрана PIT и дат.

Начальное приближение строки = ln f из строки файла опоры. Строка без опоры — NaN (из обучения исключается, из оценки — отказ). Выравнивание только по ключу, не по порядку:
сдвиг на строку вперёд ломает совпадение `rv` и ловится (`align`). Заглядывание: у каждой строки с опорой `t_max` и `tp_max` обязаны быть раньше даты прогноза (`pit_ok`).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
DIR = REPO / "data/regen/gl3v_lgbm/nh/opora"
CUT = pd.Timestamp("2021-12-31")  # dev: ни дата, ни дата цели позже
COLS = ["ticker", "date", "tp", "rv", "f", "t_max", "tp_max"]


class OporaError(SystemExit):
    """Опора не согласована с панелью (ключи, rv, даты цели) или нарушает PIT."""


def read(h: int, path: Path | None = None) -> pd.DataFrame:
    """Файл опоры горизонта h: только столбцы COLS и строки с датой ≤ 31.12.2021 (фильтр при чтении; позже — в память не попадает)."""
    p = path or DIR / f"OPORA_h{h}.parquet"
    d = pd.read_parquet(p, columns=COLS, filters=[("date", "<=", CUT.date())])
    d["date"] = pd.to_datetime(d["date"])
    if d["date"].max() > CUT:
        raise OporaError(f"отказ: опора h{h} содержит дату позже {CUT.date()}")
    return d


def pit_ok(o: pd.DataFrame) -> int:
    """Число строк с опорой, где последняя дата обучения оценки или её последняя цель не раньше даты прогноза (обязано быть 0)."""
    w = o[o["f"].notna()]
    return int(((w["t_max"] >= w["date"]) | (w["tp_max"] >= w["date"]) | w["t_max"].isna() | w["tp_max"].isna()).sum())


def align(pr: pd.DataFrame, o: pd.DataFrame) -> np.ndarray:
    """ln f на строках пар pr (NaN — нет опоры). Ключи — (бумага, дата); у строк с опорой `rv` файла равен цели пары, дата цели совпадает; иначе отказ."""
    if pit_ok(o):
        raise OporaError("отказ: опора заглядывает вперёд (t_max или tp_max не раньше даты прогноза)")
    m = pr[["ticker", "date", "tp", "y"]].merge(o, on=["ticker", "date"], how="left", suffixes=("", "_o"), validate="one_to_one")
    ok = m["rv"].notna().to_numpy()
    if not np.allclose(m.loc[ok, "y"].to_numpy(float), m.loc[ok, "rv"].to_numpy(float), rtol=1e-12) or not (m.loc[ok, "tp"].to_numpy() == m.loc[ok, "tp_o"].to_numpy()).all():
        raise OporaError("отказ: цель или дата цели опоры не совпали с панелью — выравнивание нарушено")
    f = m["f"].to_numpy(float)
    return np.where(np.isfinite(f) & (f > 0), np.log(np.where(f > 0, f, 1.0)), np.nan)


def init_vector(pr: pd.DataFrame, h: int, path: Path | None = None) -> np.ndarray:
    """Вектор ln f по строкам pr горизонта h из готового файла опоры."""
    return align(pr, read(h, path))


def has(H: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Индексы из idx, у которых опора есть (правило вида `O`: строки без опоры в обучение не берутся)."""
    idx = np.asarray(idx)
    return idx[np.isfinite(H[idx])]
