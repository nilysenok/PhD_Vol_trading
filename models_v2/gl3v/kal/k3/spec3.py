"""Ячейки Р3-KAL3 (простые версии), загрузка сохранённых рядов, алиас HAR-C, sha кода (`KAL/PROTOKOL_KAL3.md`)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from ...common.m17 import N_TICKERS
from ...common.m17_series import R, Ser, _plain
from .. import calc, spec

PROTOCOL3 = spec.KAL_DOC / "PROTOKOL_KAL3.md"
NO5 = spec.NO5  # КЛ5 нет: у простых версий нет рядов на трёх горизонтах (протокол, разд. 2)
CELLS3 = [spec.Cell("XGBH", "XGBoost простая T2H.Kv", 1, "T2H.Kv", False, NO5, (1,)),
          spec.Cell("LGBU5", "LightGBM простая T3c5.U5", 5, "T3c5.U5", False, NO5, (5,)),
          spec.Cell("HARU5", "HAR-J простая T1-U5-K6x0", 5, "T1-U5-K6x0", False, NO5, (5,))]
CARRIED = {"XGBH": "KL2", "LGBU5": "KL4", "HARU5": "KL1", "HARC": "KL1"}  # КЛ, перенесённая или заданная до (37) (протокол, разд. 4)
HARC = spec.cell("HARC", 5)  # ячейка HAR-C h5: ряд `T1-C3B-HARC-F` — её алиас, нового счёта нет
ALIAS = ("T1/T1-C3B-HARC-F_h5.parquet", "T1/T1-C3-HARC-F_h5.parquet")
SERIES = {"T2H.Kv": Ser("T2H.Kv", "XGBoost простая T2H.Kv", "XGB", ("full",), _plain("T2/T2H.Kv_h{h}_s{s}.parquet", "y", "F", True), hs=(1,)),
          "T3c5.U5": Ser("T3c5.U5", "LightGBM простая U5", "LGB", ("full",), _plain("T3/T3c5.U5.full.h{h}.s{s}.parquet", "rv", "f", True), hs=(5,)),
          "T1-U5-K6x0": Ser("T1-U5-K6x0", "HAR-J простая U5-K6x0", "HAR", ("full",), _plain("T1/T1-U5-K6x0_h{h}.parquet", "y", "f"), hs=(5,))}


def load_frames3(key: str, h: int) -> list:
    """Кадры (по зёрнам) ряда простой версии со столбцом t⁺; факт обязан совпасть с панелью, бумаг ровно 17 (как `calc.load_frames`)."""
    frames, _ = SERIES[key].load(h)
    P = calc._tp_table()[["date", "ticker", f"y{h}", f"tp{h}"]]
    out = []
    for d in frames:
        m = d.merge(P, on=["date", "ticker"], how="left")
        if m[f"tp{h}"].isna().any() or not np.allclose(m["rv"], m[f"y{h}"], rtol=1e-9):
            raise ValueError(f"{key} h={h}: t⁺ не найдено или факт не совпал с панелью")
        if m["ticker"].nunique() != N_TICKERS:
            raise calc.TickerRefusal(f"{key} h={h}: бумаг {m['ticker'].nunique()} из {N_TICKERS}")
        out.append(m.rename(columns={f"tp{h}": "tp"})[["date", "ticker", "rv", "f", "tp"]])
    return out


def alias_proof() -> str:
    """sha256 общего файла алиаса; отказ, если файлы `T1-C3B-HARC-F` и `T1-C3-HARC-F` различаются побайтно."""
    a, b = (hashlib.sha256((R / p).read_bytes()).hexdigest() for p in ALIAS)
    if a != b:
        raise SystemExit("T1-C3B-HARC-F не равен T1-C3-HARC-F побитно: алиас невозможен, нужен новый счёт и регистрация")
    return a


def reg_pairs3() -> list:
    """18 пар регистрации: id = KAL.<модель>.<вариант>."""
    return [(f"KAL.{c.model}.{v}", c.h) for c in CELLS3 for v in c.variants]


def code_sha3() -> str:
    """sha ядра (`pit.py`, `spec.py`, `calc.py`, `evalu.py`) и файлов, меняющих числа этого листа."""
    d = Path(__file__).parent
    own = "".join(f"{n}:{(d / n).read_bytes().hex()}" for n in ("spec3.py", "tables3.py"))
    return hashlib.sha256((spec.files_sha(("pit.py", "spec.py", "calc.py", "evalu.py")) + own).encode()).hexdigest()


def protocol3_sha() -> str:
    return hashlib.sha256(PROTOCOL3.read_bytes()).hexdigest()


def files_sha3() -> str:
    """sha всех .py каталога `k3` (в шапку отчёта)."""
    d = Path(__file__).parent
    return hashlib.sha256("".join(f"{p.name}:{p.read_bytes().hex()}" for p in sorted(d.glob("*.py"))).encode()).hexdigest()
