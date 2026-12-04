"""Границы листа В9-T19 и чтение с предикатом по дате ПРИ чтении: ни одна строка с датой > 2019-12-30 в память не попадает.

LIMIT — первая запрещённая дата (чтение `date < 2019-12-31`), LAST — последний разрешённый день, D_STAR — последний день валидации 2018 (параметры слоёв замораживаются на нём).
`source` — контекст `lgbm_h1f.access.source` с границей LIMIT (панель, матрица признаков `common.data`); `read_dated` — parquet с предикатом pyarrow; `check_max` — отказ в коде.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds

from models_v2.gl3v.lgbm_h1f import access

EXT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")  # входы только чтением (--data-root)
LAST = pd.Timestamp("2019-12-30")
LIMIT = LAST + pd.Timedelta(days=1)
D_STAR = pd.Timestamp("2018-12-31")  # конец валидации 2018: пары с t⁺ ≤ D_STAR оценивают параметры, потом заморозка
Y_TEST = 2019
SEEDS = (42, 43, 44)
THREADS = 3  # num_threads ≤ 3


class CutError(RuntimeError):
    """В памяти строка с датой позже 2019-12-30."""


def check_max(df: pd.DataFrame, cols=("date",), what: str = "") -> None:
    """Отказ, если в кадре есть дата позже LAST (проверяются столбцы `cols`, пустые значения пропускаются)."""
    for c in cols:
        if c in df.columns and len(df) and pd.to_datetime(df[c]).max() > LAST:
            raise CutError(f"{what or 'кадр'}: {c} = {pd.to_datetime(df[c]).max().date()} > {LAST.date()}")


def reads_problems(log: list) -> list:
    """Журнал чтений (записи `read_dated` / `calendar` / бары / `access.source`): граница позже LIMIT или максимальная дата позже LAST — нарушение."""
    bad = []
    for r in log:
        if isinstance(r, (tuple, list)):
            if pd.Timestamp(r[1]) > LIMIT:
                bad.append(f"{r[0]}: граница {r[1]} позже {LIMIT.date()}")
            continue
        if r.get("until") and pd.Timestamp(r["until"]) > LIMIT:
            bad.append(f"{r.get('file')}: граница {r['until']}")
        if r.get("max_date") and pd.Timestamp(r["max_date"]) > LAST:
            bad.append(f"{r.get('file')}: max_date {r['max_date']}")
        if r.get("max_begin") and r["max_begin"] != "NaT" and pd.Timestamp(r["max_begin"]) >= LIMIT:
            bad.append(f"{r.get('file')}: max_begin {r['max_begin']}")
    return bad


def source(ext: Path = EXT):
    """Контекст чтения входов `common.data` (features_all, features_pit_v3) с предикатом `date < LIMIT`; выход — прокладка с журналом `calls`."""
    return access.source(Path(ext), LIMIT)


def read_dated(path, columns: list, until: pd.Timestamp = LIMIT, log: list | None = None) -> pd.DataFrame:
    """parquet со строками `date < until` (предикат pyarrow при чтении); `until` не позже LIMIT, иначе отказ."""
    if until > LIMIT:
        raise CutError(f"граница чтения {until.date()} позже {LIMIT.date()}")
    t = ds.dataset(Path(path)).to_table(columns=columns, filter=ds.field("date") < until.to_pydatetime()).to_pandas()
    t["date"] = pd.to_datetime(t["date"])
    check_max(t, ("date",), str(path))
    if log is not None:
        log.append({"file": str(path), "until": str(until.date()), "rows": len(t), "max_date": str(t["date"].max().date()) if len(t) else None})
    return t
