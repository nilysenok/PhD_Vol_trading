"""Сверка опоры с опубликованными рядами базовой HAR-J (только чтение файлов копии HAR-J; код HAR-J не запускается) и М17 в двух чтениях.

Ряды — `ITOG2/ryady/HARJ_<id>_h{h}.parquet` и `…_T2019_h{h}.parquet` (full 2017–2025; тест 2019: даты 2018–2019). М17 — действующие `common.evalq` и `common.m17`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17 as M17

from .panel import HORIZONS, sha_file

HARJ = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj")
ID = "K14.L6250.J5-6-8-10-12.W62.U125"
RYADY = HARJ / "docs/plany/harj/ITOG2/ryady"
ZAPISKA = HARJ / "docs/plany/harj/ITOG2/ZAPISKA_CHATAM.md"
ENGINE_DIR = HARJ / "data/regen/gl3v/HARJ/CENTR/K14"  # ряды движка: n_train, anchor, f_nof, up
FULL_YEARS = tuple(range(2017, 2026))
TP_LAST = pd.Timestamp("2025-12-31")


def path(h: int, t2019: bool = False) -> Path:
    return RYADY / f"HARJ_{ID}_{'T2019_' if t2019 else ''}h{h}.parquet"


def published(h: int, t2019: bool = False) -> pd.DataFrame:
    df = pd.read_parquet(path(h, t2019))
    df["date"], df["tp"] = pd.to_datetime(df["date"]), pd.to_datetime(df["tp"])
    return df.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)


def zapiska_shas() -> dict:
    """{имя файла ряда: sha256} из ZAPISKA_CHATAM.md (строки вида `имя.parquet — <64 hex>`)."""
    out = {}
    for line in ZAPISKA.read_text(encoding="utf-8").splitlines():
        parts = line.split(" — ")
        if len(parts) == 2 and parts[0].endswith(".parquet") and len(parts[1].strip()) == 64:
            out[parts[0].strip()] = parts[1].strip()
    return out


def series_shas() -> dict:
    """Пересчитанные sha256 шести рядов (full и T2019, h1/h5/h22): {имя файла: sha256}."""
    return {path(h, t).name: sha_file(path(h, t)) for t in (False, True) for h in HORIZONS}


def compare(mine: pd.DataFrame, pub: pd.DataFrame, years=None) -> dict:
    """Строки `mine` (с `f`, нужные годы даты) против ряда `pub`: ключи, tp, rv, repl — точно; f — максимум относительного расхождения."""
    m = mine[mine["f"].notna()] if years is None else mine[mine["date"].dt.year.isin(years) & mine["f"].notna()]
    m = m.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
    pb = pub if years is None else pub[pub["date"].dt.year.isin(years)]
    pb = pb.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
    same = len(m) == len(pb) and (m["ticker"].to_numpy() == pb["ticker"].to_numpy()).all() and (m["date"].to_numpy() == pb["date"].to_numpy()).all()
    out = {"n_mine": len(m), "n_pub": len(pb), "keys": bool(same)}
    if not same:
        return out | {"tp": False, "rv": False, "repl": False, "max_rel_f": float("inf")}
    out["tp"] = bool((m["tp"].to_numpy() == pb["tp"].to_numpy()).all())
    out["rv"] = bool((m["rv"].to_numpy() == pb["rv"].to_numpy()).all())
    out["repl"] = bool((m["repl"].to_numpy() == pb["repl"].to_numpy()).all())
    out["max_rel_f"] = float(np.max(np.abs(m["f"].to_numpy() - pb["f"].to_numpy()) / np.abs(pb["f"].to_numpy())))
    return out


def m17_value(df: pd.DataFrame, reading: str, years) -> float:
    """М17 ряда: чтение 'A' — год даты прогноза в `years`; 'B' — дополнительно дата цели ≤ 31.12.2025. Строки без `f` и с rv ≤ 0 не входят (как в `evalq.align`)."""
    d = df[df["f"].notna() & df["date"].dt.year.isin(list(years))]
    if reading == "B":
        d = d[d["tp"] <= TP_LAST]
    elif reading != "A":
        raise ValueError(f"чтение {reading!r}")
    L = evalq.align({"x": d[["date", "ticker", "rv", "f"]]})
    return float(M17.m17(M17.per_ticker(L, ["x"], list(years)))["x"])
