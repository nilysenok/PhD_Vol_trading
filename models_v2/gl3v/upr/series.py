"""Р2-U: чтение рядов в формате evalq (date, ticker, rv, f); T2 — по зёрнам; прогрев 2016 исключён."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from models_v2.gl3v.upr import spec as S


def load(id_: str, h: int, new_dir: Path | None = None) -> list:
    """Кадры ряда: один у T1, три (по зёрнам) у T2. new_dir — подмена каталога новых рядов (U) для тестов."""
    ps = S.paths(id_, h)
    if new_dir is not None and S.is_new(id_):
        ps = [new_dir / p.name for p in ps]
    out = []
    for p in ps:
        d = pd.read_parquet(p).rename(columns={"y": "rv"})  # T1: f — прогноз RV, F — множитель К3; T2: F — прогноз RV
        d = (d.drop(columns="f", errors="ignore").rename(columns={"F": "f"}) if id_.startswith("T2") else d)[["date", "ticker", "rv", "f"]]
        d["date"] = pd.to_datetime(d["date"])
        out.append(d[d["date"].dt.year >= 2017].reset_index(drop=True))
    return out
