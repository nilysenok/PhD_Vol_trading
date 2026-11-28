"""Загрузка сохранённых рядов для листа Р4-STAT: версии из `FIX_h*.json` и текущие ряды матрицы. Только чтение, без обучения; строки позже 2025 отбрасываются при чтении."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..common import m17_series as ms
from ..common.data import ROOT

LAST = 2025  # последний читаемый год
FIX = ROOT / "docs/otchety/gl3v/FIX"
STAT = ROOT / "docs/otchety/gl3v/STAT"


class NoSeries(Exception):
    """Ряда нет: сообщение — причина."""


def read_frame(path: Path) -> pd.DataFrame:
    """Файл ряда -> (date, ticker, rv, f): цель `rv` или `y`; прогноз `f_s0` (КЛ-файл), `f` или `F`. Строки вне 2017–2025 не читаются дальше."""
    if not Path(path).exists():
        raise NoSeries(f"нет файла {Path(path)}")
    d = pd.read_parquet(path, filters=[("date", "<=", pd.Timestamp(f"{LAST}-12-31"))])  # строки ≥ 2026 не материализуются
    rv = next(c for c in ("rv", "y", "rv_actual") if c in d.columns)
    f = next(c for c in ("f_s0", "f", "F", "rv_pred") if c in d.columns)
    out = d.rename(columns={rv: "rv", f: "f"})[["date", "ticker", "rv", "f"]].copy()
    out["date"] = pd.to_datetime(out["date"])
    return out[out["date"].dt.year.between(2017, LAST)].reset_index(drop=True)


def fix_versions(h: int) -> list:
    """Версии манифеста FIX_h<h>.json (список словарей)."""
    return json.loads((FIX / f"FIX_h{h}.json").read_text(encoding="utf-8"))["versions"]


def find_version(h: int, series_id: str, kl: str) -> dict:
    """Версия манифеста по (id ряда, КЛ); нет — NoSeries."""
    got = [v for v in fix_versions(h) if v["series_id"] == series_id and v["kl"] == kl]
    if not got:
        raise NoSeries(f"FIX_h{h}: нет версии {series_id} {kl}")
    return got[0]


def version_files(v: dict, window: str) -> list:
    """Файлы ряда версии для окна: калиброванная (КЛ ≠ КЛ0) — `KAL.*.<dev|full>.h<h>`; КЛ0 — исходные файлы зёрен."""
    paths = [ROOT / p for p in v["series"]]
    kal = [p for p in paths if "/KAL/" in str(p) and f".{window}." in p.name]
    return kal if v["kl"] != "KL0" and kal else [p for p in paths if "/KAL/" not in str(p)]


def version_frames(v: dict, window: str) -> list:
    """Кадры версии (по зёрнам) для окна dev | full."""
    return [read_frame(p) for p in version_files(v, window)]


PRINT = {"har": "har", "hyb": "hybrid_adaptive"}  # печатные ряды диссертации (WF)
M7 = {"gjr": "GJRZ", "lstm": "LSTM", "gru": "GRU"}  # ряды M7 (как в `m17_series`: gjrz, lstm, gru)


def current(key: str, h: int) -> list:
    """Текущий расширенный ряд (M7: gjr, lstm, gru — full-файлы) или печатный (har, hyb); кадры по зёрнам, нет файла — NoSeries."""
    if key in M7:
        return [read_frame(ms.R / f"M7/M7-{M7[key]}-full_h{h}.parquet")]
    if key in PRINT:
        return [read_frame(ms.WF / f"{PRINT[key]}_h{h}_annual.parquet")]
    raise NoSeries(f"нет ряда {key}")
