"""Охрана дат и замок. Предел блока 2026-02-03: любая строка с датой или датой цели позже — отказ (`Refusal`) до счёта.

Прежние модули читают с границей 2026-03-02 (в каждом своя константа `FORBIDDEN_FROM`); `limits()` на время контекста переводит её на 2026-02-04 (предикат при чтении), после выхода возвращает.
Замок одноразовый: создаётся эксклюзивно до чтения данных 2026 года; при сбое после замка пишется запись об отказе, а число 2026 года не печаталось — снять замок вручную можно только по этой записи.
"""
from __future__ import annotations

import contextlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_nhp26 import spec
from models_v2.gl3v.lgbm_nhp26.spec import Refusal

DATE_COLS = ("date", "tp", "tpan", "tcal")


def day_ok(d, limit: pd.Timestamp = spec.LIMIT) -> bool:
    """Дата проходит предел: 03.02.2026 — да; 04.02.2026 и 02.03.2026 — нет."""
    return pd.Timestamp(d) <= limit


def check_dates(df: pd.DataFrame, what: str, cols=DATE_COLS, limit: pd.Timestamp = spec.LIMIT) -> pd.DataFrame:
    """Отказ, если в столбцах дат кадра есть значение позже предела (NaT пропускается). Возвращает кадр."""
    for c in cols:
        if c in df.columns and len(df):
            mx = pd.to_datetime(df[c]).max()
            if pd.notna(mx) and mx > limit:
                raise Refusal(f"{what}: столбец {c}, дата {mx.date()} позже предела {limit.date()}")
    return df


@contextlib.contextmanager
def limits(until: pd.Timestamp = spec.UNTIL):
    """Граница чтения h22-модулей (`FORBIDDEN_FROM`) = `until` (не позже 2026-02-04) внутри контекста."""
    from models_v2.gl3v.lgbm_h22f import window as w1
    from models_v2.gl3v.lgbm_h22g import window as w2
    from models_v2.gl3v.lgbm_h22k import window as w3
    from models_v2.gl3v.lgbm_h22m import window as w4
    if until > spec.UNTIL:
        raise Refusal(f"граница чтения {until.date()} позже {spec.UNTIL.date()}")
    mods = [m for m in (w1, w2, w3, w4)]
    old = [m.FORBIDDEN_FROM for m in mods]
    for m in mods:
        m.FORBIDDEN_FROM = until
    try:
        yield
    finally:
        for m, v in zip(mods, old):
            m.FORBIDDEN_FROM = v


def take_lock(p: dict) -> None:
    p["lock"].parent.mkdir(parents=True, exist_ok=True)
    for k in ("series", "res_md", "res_json"):
        if Path(p[k]).exists():
            raise Refusal(f"запуск уже выполнен (есть {Path(p[k]).name}); повтор отказан")
    try:
        f = open(p["lock"], "x", encoding="utf-8")
    except FileExistsError:
        raise Refusal(f"замок {Path(p['lock']).name} уже есть; повтор отказан") from None
    with f:
        f.write(f"запуск начат {time.strftime('%Y-%m-%d %H:%M:%S')}\n")


def abort(p: dict, exc: BaseException, printed: bool = False) -> None:
    Path(p["abort"]).write_text(f"{type(exc).__name__}: {exc}\nчисло 2026 года {'ПЕЧАТАЛОСЬ' if printed else 'не печаталось'}; замок оставлен\n", encoding="utf-8")


def sverka(mine: pd.DataFrame, ref: pd.DataFrame, col_m: str = "f", col_r: str = "f", what: str = "") -> float:
    """Часть 2017–2025: ключи (date, ticker) и дата цели равны, max |Δ ln| ≤ 1e-12. Кадры уже отрезаны по году даты ≤ 2025."""
    a = mine.sort_values(["date", "ticker"]).reset_index(drop=True)
    b = ref.sort_values(["date", "ticker"]).reset_index(drop=True)
    if len(a) != len(b) or not ((a["date"].to_numpy() == b["date"].to_numpy()).all() and (a["ticker"].to_numpy() == b["ticker"].to_numpy()).all()):
        raise Refusal(f"{what}: ключи части 2017–2025 не равны ряду ворот ({len(a)} против {len(b)} строк)")
    mx = float(np.max(np.abs(np.log(a[col_m].to_numpy(float)) - np.log(b[col_r].to_numpy(float))))) if len(a) else 0.0
    if not mx <= spec.TOL:
        raise Refusal(f"{what}: max |Δ ln| = {mx!r} > {spec.TOL}")
    return mx


def split_year(df: pd.DataFrame) -> tuple:
    """(строки с годом даты ≤ 2025, строки 2026 года); год — по дате прогноза."""
    y = pd.to_datetime(df["date"]).dt.year.to_numpy()
    return df[y <= 2025].reset_index(drop=True), df[y == 2026].reset_index(drop=True)
