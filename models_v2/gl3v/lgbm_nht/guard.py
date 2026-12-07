"""Отказы в коде (независимые литералы: тесты-мутанты подменяют `spec`, не эти границы): обучение, валидация, пул калибровки, журнал открытий теста."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

TRAIN_MAX = pd.Timestamp("2017-12-31")
VAL_FIRST, VAL_LAST = pd.Timestamp("2018-01-01"), pd.Timestamp("2018-12-31")


class GuardError(RuntimeError):
    """Нарушена граница обучения, валидации или калибровки."""


def check_train(pr: pd.DataFrame, idx) -> None:
    """Ни одна обучающая пара не имеет цели (и даты) позже 31.12.2017."""
    if len(idx) == 0:
        raise GuardError("пустое обучение")
    tp, dt = pd.to_datetime(pr.loc[idx, "tp"]), pd.to_datetime(pr.loc[idx, "date"])
    if tp.max() > TRAIN_MAX or dt.max() > TRAIN_MAX:
        raise GuardError(f"обучающая пара: t⁺ {tp.max().date()} / дата {dt.max().date()} позже {TRAIN_MAX.date()}")


def check_val(frame: pd.DataFrame, what: str = "валидация") -> None:
    """Валидация и пул калибровки: только даты прогноза 2018 года и t⁺ ≤ 31.12.2018."""
    if not len(frame):
        raise GuardError(f"{what}: пусто")
    d, tp = pd.to_datetime(frame["date"]), pd.to_datetime(frame["tp"])
    if d.min() < VAL_FIRST or d.max() > VAL_LAST or tp.max() > VAL_LAST:
        raise GuardError(f"{what}: даты {d.min().date()}…{d.max().date()}, t⁺ до {tp.max().date()} вне 2018 года")


def log_opening(path: Path, what: str, m17: float) -> None:
    """Открытие теста 2019 — одна строка журнала (время по часам машины)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps({"time": time.strftime("%d.%m.%Y %H:%M:%S"), "what": what, "m17_test": round(m17, 9)}, ensure_ascii=False) + "\n")
