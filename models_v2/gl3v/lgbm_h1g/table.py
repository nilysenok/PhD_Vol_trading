"""Таблица признаков кандидата по ключу (date, ticker) для dev и full: объём — `lgbm_h1f.table.build` (набор без баров), диапазон — `bars.bars_table`.

Слияние с панелью — левое по (date, ticker): дата панели без строки в таблице сессий получает lx = lx5 = NaN (NaN остаётся NaN, дерево обращается с
пропуском само). Строки таблицы сессий, которых нет в панели, отбрасываются, но в окно lx5 соседних дней входят (`DOPOLNENIE.md`). Поведение признаков не менялось.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_h1a import guard
from models_v2.gl3v.lgbm_h1f import table as t1f
from models_v2.gl3v.lgbm_h1g import bars, spec

VOL = ("vol20", "vol60")


def build(c: spec.S.Cand, panel: pd.DataFrame, ext: Path, scope: str, journal: list | None = None) -> pd.DataFrame:
    """(date, ticker) + признаки кандидата; панель — `data.load(scope, 'diss')`. Для набора без баров бары не читаются."""
    F = t1f.build(replace(c, bars=False, names=VOL), panel, ext, scope)
    if c.bars:
        F = F.merge(bars.bars_table(ext, scope, journal), on=["date", "ticker"], how="left", validate="one_to_one")
    F = F[["date", "ticker"] + list(c.names)].sort_values(["ticker", "date"]).reset_index(drop=True)
    if scope == "dev":
        guard.check_dates(F)
    elif F["date"].max() >= spec.FWD_FROM:
        raise RuntimeError("в таблице признаков full есть даты ≥ 2026-03-02")
    if F.duplicated(["date", "ticker"]).any():
        raise ValueError("дубли ключей в таблице признаков")
    return F
