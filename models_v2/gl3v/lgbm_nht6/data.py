"""Загрузка и сборка входов: цели строк 2019 года убираются из памяти сразу после загрузчика; опора — общий файл для обучающих строк, файл прогона для строк оценки.

Загрузчик `lgbm_nht.h5run.prepare` (импорт, не правится) читает цели 2019 года внутри `eng.matrix`; `assemble` обнуляет их (все столбцы `y*` строк с t⁺ позже 31.12.2018) до любого другого шага.
Файл опоры прогона читается без столбца `rv` (проекция при чтении). Цели возвращает только `Data.opened_rv()` — для `--t19` после замка; при `reveal=False` их в памяти нет.
Опора: обучающие строки (дата ≤ `common_last`, t⁺ ≤ 31.12.2018) — `OPORA_h5.parquet` (честные годовые якоря); строки с датой позже `common_last` — `OPORA_T2019_h5.parquet`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_nh5 import opora
from models_v2.gl3v.lgbm_nht6 import spec

Y_COL = re.compile(r"yc?\d*")


@dataclass
class Data:
    sp: dict
    pr: pd.DataFrame  # цели строк с t⁺ > 2018-12-31 — NaN
    Xs: np.ndarray
    ylog: np.ndarray
    m: pd.DataFrame  # опора в порядке строк пар
    anchors: pd.DataFrame
    hidden: pd.DataFrame | None  # исходные y-столбцы скрытых строк (только reveal=True)

    def opened_rv(self) -> pd.Series:
        """Цели строк (RV) с восстановленными скрытыми значениями; без `reveal` — отказ."""
        if self.hidden is None:
            raise RuntimeError("цели строк 2019 года не загружены (dry): открытие их запрещено")
        y = self.pr["y"].copy()
        y.loc[self.hidden.index] = self.hidden["y"]
        return y


def read_run(path: Path, first_after: pd.Timestamp, log: list | None = None) -> pd.DataFrame:
    """Строки файла прогона с датой > first_after, ≤ 2019-12-30, t⁺ ≤ 2020-02-10; столбец `rv` НЕ читается (NaN)."""
    cols = [c for c in opora.COLS if c != "rv"]
    d = pd.read_parquet(path, columns=cols, filters=[("date", ">", first_after), ("date", "<=", spec.LAST), ("tp", "<=", spec.TARGET_LAST)])
    if len(d) and (pd.to_datetime(d["date"]).max() > spec.LAST or pd.to_datetime(d["date"]).min() <= first_after):
        raise opora.OporaError(f"{path.name}: даты вне ({first_after.date()}; {spec.LAST.date()}]")
    if log is not None:
        log.append({"file": str(path), "date_after": str(first_after.date()), "date_last": str(spec.LAST.date()), "columns": cols, "rows": int(len(d))})
    return d.assign(rv=np.nan)[opora.COLS]


def opora_frames(common_last: pd.Timestamp, log: list, common_path: Path | None = None, run_path: Path | None = None) -> tuple:
    """(общий, прогона): обучающие строки — из общего файла (дата ≤ common_last, t⁺ ≤ 31.12.2018), остальные — из файла прогона; пересечения по ключу нет."""
    c = opora.read(common_path or spec.OPORA_COMMON, common_last, log, tp_bound=spec.TRAIN_END)
    r = read_run(run_path or spec.OPORA_RUN, common_last, log)
    both = set(zip(c["ticker"], c["date"])) & set(zip(r["ticker"], r["date"]))
    if both:
        raise opora.OporaError(f"строки в обоих файлах опоры: {len(both)}")
    return c, r


def attach_two(pr: pd.DataFrame, c: pd.DataFrame, r: pd.DataFrame) -> pd.DataFrame:
    """Опора в порядке строк пар: каждая часть присоединяется со своими охранами (у частей разные оценки при одной дате якоря — общая проверка постоянства коэффициента их смешала бы)."""
    check_run_tp(pr, r)
    mc, mr = opora.attach(pr, c), opora.attach(pr, r)
    inrun = pd.MultiIndex.from_frame(pr[["ticker", "date"]]).isin(pd.MultiIndex.from_frame(r[["ticker", "date"]]))
    m = mc.copy()
    m.loc[inrun] = mr.loc[inrun]
    return m


def check_run_tp(pr: pd.DataFrame, r: pd.DataFrame) -> None:
    """У строк файла прогона (без `rv`) сверка даты цели с парой: `opora.attach` сверяет только строки с `rv`."""
    m = pr[["ticker", "date", "tp"]].merge(r[["ticker", "date", "tp"]], on=["ticker", "date"], suffixes=("", "_op"), validate="one_to_one")
    if len(m) != len(r) or not (m["tp"].to_numpy() == m["tp_op"].to_numpy()).all():
        raise opora.OporaError("файл прогона: дата цели строки не равна t⁺ пары или строки нет среди пар")


def hide_targets(pr: pd.DataFrame, ylog: np.ndarray, reveal: bool) -> tuple:
    """(pr, ylog, hidden): все столбцы `y*` строк с t⁺ > 2018-12-31 обнулены; исходные — только при reveal."""
    pr, ylog = pr.copy(), np.asarray(ylog, float).copy()
    hide = (pd.to_datetime(pr["tp"]) > spec.HIDE_FROM).to_numpy()
    ycols = [c for c in pr.columns if Y_COL.fullmatch(c)]
    hidden = pr.loc[hide, ycols].copy() if reveal else None
    pr.loc[hide, ycols] = np.nan
    ylog[hide] = np.nan
    return pr, ylog, hidden


def assemble(prep: tuple, common_last: pd.Timestamp, reveal: bool, log: list, common_path: Path | None = None, run_path: Path | None = None) -> Data:
    """prep = (sp, pr, Xs, ylog, anchors) из загрузчика; цели скрываются ДО присоединения опоры."""
    sp, pr, Xs, y, A = prep
    pr, y, hidden = hide_targets(pr, y, reveal)
    c, r = opora_frames(common_last, log, common_path, run_path)
    return Data(sp, pr, Xs, y, attach_two(pr, c, r), A, hidden)


def load_prep(ext: Path, log: list) -> tuple:
    """Настоящий загрузчик: пары и матрица F15 (дата ≤ 2019-12-30), спецификация GF175, якоря m252."""
    from models_v2.gl3v.lgbm_nht import h5run
    return h5run.prepare(ext, log)
