"""Отказы в коде с независимыми литералами (тесты-мутанты подменяют `spec`, а не эти границы): обучение, оценка валидации, источник опоры, чтение.

Чтение опоры — предикат pyarrow при чтении: строки обучения (дата < 2018-01-01) из общего файла, строки 2018 года (дата в 2018 году) из файла прогона теста 2019;
цель строки опоры (`tp`) не позже 2018-12-31 в обоих файлах (цели 2019 года в память не попадают).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TRAIN_MAX = pd.Timestamp("2017-12-31")
VAL_FIRST, VAL_LAST = pd.Timestamp("2018-01-01"), pd.Timestamp("2018-12-31")
UNTIL = pd.Timestamp("2019-01-01")


class GuardError(RuntimeError):
    """Нарушена граница обучения, оценки, источника опоры или чтения."""


def check_train(pr: pd.DataFrame, idx) -> None:
    """Ни одна обучающая пара не имеет цели (и даты) позже 31.12.2017."""
    if len(idx) == 0:
        raise GuardError("пустое обучение")
    tp, dt = pd.to_datetime(pr.loc[idx, "tp"]), pd.to_datetime(pr.loc[idx, "date"])
    if tp.max() > TRAIN_MAX or dt.max() > TRAIN_MAX:
        raise GuardError(f"обучающая пара: t⁺ {tp.max().date()} / дата {dt.max().date()} позже {TRAIN_MAX.date()}")


def check_loaded(df: pd.DataFrame, what: str = "кадр") -> None:
    """В памяти нет строк с датой или датой цели позже 2018-12-31 (читать их нельзя вовсе)."""
    for c in ("date", "tp"):
        if c in df.columns and len(df) and pd.to_datetime(df[c]).max() > VAL_LAST:
            raise GuardError(f"{what}: {c} = {pd.to_datetime(df[c]).max().date()} позже {VAL_LAST.date()}")


def val_mask(df: pd.DataFrame) -> np.ndarray:
    """Строки оценки: дата прогноза в 2018 году и дата цели ≤ 31.12.2018. Строка 2019 года в оценку не входит."""
    d, tp = pd.to_datetime(df["date"]), pd.to_datetime(df["tp"])
    return ((d >= VAL_FIRST) & (d <= VAL_LAST) & (tp <= VAL_LAST)).to_numpy()


def check_val(df: pd.DataFrame, what: str = "оценка") -> None:
    """Всё, что идёт в оценку: только даты прогноза 2018 года и цель ≤ 31.12.2018; пусто — отказ."""
    if not len(df):
        raise GuardError(f"{what}: пусто")
    if not val_mask(df).all():
        raise GuardError(f"{what}: есть строка вне валидации 2018 (дата или цель за 2018 годом)")


def reads_problems(log: list) -> list:
    """Журнал чтений: граница позже 2019-01-01, максимальная дата позже 2018-12-31 или цель опоры позже 2018-12-31 — нарушение (чтений цели 2019 года нет)."""
    bad = []
    for r in log:
        if isinstance(r, (tuple, list)):
            if pd.Timestamp(r[1]) > UNTIL:
                bad.append(f"{r[0]}: граница {r[1]}")
            continue
        for k in ("until", "date_until", "begin_until"):
            if r.get(k) and pd.Timestamp(r[k]) > UNTIL:
                bad.append(f"{r.get('file')}: {k} {r[k]}")
        for k in ("max_date", "max_tp", "tp_max", "max_begin"):
            if r.get(k) and r[k] != "NaT" and pd.Timestamp(r[k]) > (UNTIL if k == "max_begin" else VAL_LAST):
                bad.append(f"{r.get('file')}: {k} {r[k]}")
        if r.get("target_only"):
            bad.append(f"{r.get('file')}: чтение цели 2019 года")
    return bad


def read_opora(general: Path, run: Path, cols: list, log: list | None = None, split: pd.Timestamp = VAL_FIRST) -> pd.DataFrame:
    """Опора строк пар: дата < split — общий файл (честные якоря), дата от split до 2018-12-31 — файл прогона (оценка по парам 2014–2017); цель строки ≤ 2018-12-31."""
    def rd(p: Path, lo, hi):
        d = pd.read_parquet(p, columns=cols, filters=[("date", ">=", lo), ("date", "<", hi), ("tp", "<=", VAL_LAST)])
        d["date"] = pd.to_datetime(d["date"])
        if log is not None:
            log.append({"file": str(p), "date_from": str(lo.date()), "date_until": str(hi.date()), "tp_max": str(VAL_LAST.date()), "rows": int(len(d))})
        return d
    g, t = rd(Path(general), pd.Timestamp("1990-01-01"), split), rd(Path(run), split, UNTIL)
    check_opora_split(g, t)
    out = pd.concat([g, t], ignore_index=True)
    check_loaded(out, "опора")
    if out.duplicated(["ticker", "date"]).any():
        raise GuardError("опора: дубли ключей после объединения файлов")
    return out


def check_opora_split(general: pd.DataFrame, run: pd.DataFrame) -> None:
    """Строки обучения (до 2018 года) берут опору общего файла, строки 2018 года — файла прогона: оценка прогона к обучающей строке не применяется."""
    if len(general) and pd.to_datetime(general["date"]).max() >= VAL_FIRST:
        raise GuardError("опора: общий файл дал строку 2018 года")
    if len(run) and pd.to_datetime(run["date"]).min() < VAL_FIRST:
        raise GuardError("опора: файл прогона дал обучающую строку (дата раньше 2018 года)")
