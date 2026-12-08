"""Пакет Z11: чтение рядов цепочки и панелей (только чтение; данные позже 27.02.2026 не читаются).

Ряд цепочки — `<имя>_{full,T2019,Y2026}_h{1,5,22}.parquet` (ticker, date, tp, f, rv, loss). Панели — `panel_r/PANEL_R_{full,T2019,Y2026}_h*.parquet` (строки `v_m17`).
`zagruzit` склеивает ряд и панель по (ticker, date): столбец `f_gib` — прогноз цепочки, остальные `f_*` — три закрытые компоненты и ряды пула. Ключи, tp и rv обязаны совпасть.
Второй период — «по 03.02.2026»: строки full и Y2026; без ряда цепочки на 2026 год `f_gib` пуст (ждёт круга 7).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import krug1 as K1, krug3_g3 as K3, metr

GRANICA = pd.Timestamp("2026-02-27")
GOR = (1, 5, 22)
ZERNA = list(K1.ZERNA)
PANEL_R = K3.PANEL_R
PERIODY = ("full", "T2019", "Y2026")
ZAKRYTYE = ("Гибрид", "HAR-J", "XGBoost", "LightGBM")
PUL_LUCHSHIE = (("опора XGBoost", "f_xgb_opora"), ("HAR-C", "f_harc"), ("GRU", "f_gru"))
DOP_MODELI = (("LSTM", "f_lstm"), ("HAR-J (точная)", "f_harj_toch"))
KOLONKI = ("f_harj", "f_lgbm", "f_xgb", "f_xgb_opora", "f_harc", "f_gru", "f_lstm", "f_harj_toch")


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fajl_ryada(kat, imya: str, per: str, h: int) -> Path:
    return Path(kat) / f"{imya}_{per}_h{h}.parquet"


def modeli(h: int) -> dict:
    """Имя модели → столбец (или список столбцов: зёрна LightGBM h5, потеря — среднее по зёрнам, как в записке): три закрытые, затем лучшие ряды пула и справочные."""
    m = {"Гибрид": "f_gib", "HAR-J": "f_harj", "XGBoost": "f_xgb", "LightGBM": ZERNA if h == 5 else "f_lgbm"}
    return m | dict(PUL_LUCHSHIE) | dict(DOP_MODELI)


def stolbcy(col) -> list:
    return [col] if isinstance(col, str) else list(col)


def est(P: pd.DataFrame, col) -> bool:
    """Ряд есть на всех строках среза: столбцы существуют и без пропусков (частичное покрытие М17 молча не считаем)."""
    c = stolbcy(col)
    return all(x in P.columns for x in c) and bool(P[c].notna().all().all()) and len(P) > 0


def _ryad(kat, imya, per, h) -> pd.DataFrame | None:
    f = fajl_ryada(kat, imya, per, h) if kat is not None else None
    if f is None or not f.exists():
        return None
    R = pd.read_parquet(f)
    if list(R.columns) != ["ticker", "date", "tp", "f", "rv", "loss"]:
        raise ValueError(f"{f.name}: столбцы {list(R.columns)}")
    if not (np.isfinite(R["f"]).all() and (R["f"] > 0).all()):
        raise ValueError(f"{f.name}: прогноз не число или ≤ 0")
    bad = np.abs(metr.qlike(R["f"], R["rv"]) - R["loss"]).max()
    if bad > 1e-9:
        raise ValueError(f"{f.name}: loss не равна QLIKE(f, rv), макс. расхождение {bad:.2e}")
    return R


def zagruzit(h: int, per: str, kat, imya: str, panel_dir=PANEL_R) -> pd.DataFrame:
    """Срез `per` горизонта h: ключи, rv, ряды компонент и пула и `f_gib` (NaN, если ряда цепочки нет)."""
    pan = pd.read_parquet(Path(panel_dir) / f"PANEL_R_{per}_h{h}.parquet")
    pan = pan[pan["v_m17"]]
    if per == "T2019":
        pan = pan[pan["date"].dt.year == 2019]
    cols = [c for c in KOLONKI if c in pan.columns] + (ZERNA if h == 5 else [])
    P = pan[["ticker", "date", "tp", "rv", *cols]].sort_values(["ticker", "date"]).reset_index(drop=True)
    if P["date"].max() > GRANICA or P["tp"].max() > GRANICA:
        raise ValueError(f"{per} h{h}: в панели даты позже 27.02.2026")
    R = _ryad(kat, imya, per, h)
    if R is None:
        return P.assign(f_gib=np.nan)
    R = R.sort_values(["ticker", "date"]).reset_index(drop=True)
    if len(R) != len(P) or (R["ticker"].to_numpy() != P["ticker"].to_numpy()).any() or (R["date"].to_numpy() != P["date"].to_numpy()).any():
        raise ValueError(f"{imya} {per} h{h}: ключи ряда ({len(R)}) и панели ({len(P)}) расходятся")
    if (R["tp"].to_numpy() != P["tp"].to_numpy()).any() or not np.allclose(R["rv"].to_numpy(), P["rv"].to_numpy(), rtol=1e-9, atol=0):
        raise ValueError(f"{imya} {per} h{h}: tp или rv ряда расходятся с панелью")
    return P.assign(f_gib=R["f"].to_numpy())


def vse_sreza(kat, imya: str, kat2026=None, panel_dir=PANEL_R) -> dict:
    """{(период, h): кадр}: 'full', 'T2019', 'Y2026' (ряд цепочки на 2026 год — из `kat2026`) и 'full2026' = full + Y2026 (второй период, по 03.02.2026)."""
    D = {}
    for h in GOR:
        D[("full", h)] = zagruzit(h, "full", kat, imya, panel_dir)
        D[("T2019", h)] = zagruzit(h, "T2019", kat, imya, panel_dir)
        D[("Y2026", h)] = zagruzit(h, "Y2026", kat2026, imya, panel_dir)
        D[("full2026", h)] = pd.concat([D[("full", h)], D[("Y2026", h)]], ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    return D


def okno_perioda(per: str) -> tuple:
    """Годы даты прогноза периода (год — по дате прогноза, не цели)."""
    return {"full": (2017, 2025), "full_bez2022": (2017, 2025), "T2019": (2019, 2019), "full2026": (2017, 2026)}[per]
