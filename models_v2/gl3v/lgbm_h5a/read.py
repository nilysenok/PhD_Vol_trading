"""Чтение входов с предикатом даты ПРИ чтении и второй страховкой после чтения.

Граница окна: (bound, strict) — «дата < bound» (full: bound = 2026-03-02) или «дата ≤ bound» (dev). Строка за границей в память не попадает (предикат pyarrow);
если попала (предикат не сработал), `check_dates` — отказ. Каждое чтение пишется в журнал (путь, граница, число строк).
Файлы окна после 2021 (`_add_`) читает только `gate.py` через `frames.full_frames`; этот модуль путей не выбирает.
"""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.lgbm_h5a import spec


class Refusal(Exception):
    """Отказ до расчёта: чтение вне границы окна, несовпадение входов."""


def predicate(bound: pd.Timestamp, strict: bool) -> list:
    return [("date", "<" if strict else "<=", bound)]


def check_dates(d: pd.DataFrame, bound: pd.Timestamp, strict: bool, what: str) -> None:
    if len(d):
        mx = pd.to_datetime(d["date"]).max()
        if (mx >= bound) if strict else (mx > bound):
            raise Refusal(f"{what}: прочитана дата {mx.date()} за границей окна ({'<' if strict else '≤'} {bound.date()}); строки отложенной выборки не читаются")


def read(path, columns: list, bound: pd.Timestamp, strict: bool, log: list | None = None) -> pd.DataFrame:
    """Таблица parquet со столбцами `columns`, предикат даты при чтении; столбец `date` — datetime64."""
    d = pd.read_parquet(path, columns=columns, filters=predicate(bound, strict))
    d["date"] = pd.to_datetime(d["date"])
    check_dates(d, bound, strict, str(path))
    if log is not None:
        log.append({"file": str(path), "bound": f"{'<' if strict else '≤'} {bound.date()}", "rows": int(len(d))})
    return d


def guard_frame(fr: pd.DataFrame, bound: pd.Timestamp, strict: bool, what: str) -> pd.DataFrame:
    """Дата и t⁺ каждой строки кадра — внутри границы окна."""
    for col in ("date", "tp"):
        check_dates(fr.assign(date=pd.to_datetime(fr[col])), bound, strict, f"{what}, столбец {col}")
    return fr


def forbidden_from() -> pd.Timestamp:
    """Граница отложенной выборки читается в момент вызова (тесты подменяют её мутантом)."""
    return spec.FORBIDDEN_FROM
