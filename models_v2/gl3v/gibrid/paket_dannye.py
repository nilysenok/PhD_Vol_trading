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

from . import krug1 as K1, krug3_g3 as K3, metr, pravila_p as PP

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


def fajl_paneli(panel_dir, per: str, h: int) -> Path:
    """Файл панели периода: `PANEL_R_<per>_h<h>` (круги 1–6) или `PANEL_R7_<per>_h<h>` (круг 7, есть XGBoost 2026 года)."""
    for p in ("PANEL_R", "PANEL_R7"):
        f = Path(panel_dir) / f"{p}_{per}_h{h}.parquet"
        if f.exists():
            return f
    raise FileNotFoundError(f"{panel_dir}: нет панели {per} h{h}")


def modeli(h: int) -> dict:
    """Имя модели → столбец (или список столбцов: зёрна LightGBM h5, потеря — среднее по зёрнам, как в записке): три закрытые, затем лучшие ряды пула и справочные."""
    m = {"Гибрид": "f_gib", "HAR-J": "f_harj", "XGBoost": "f_xgb", "LightGBM": ZERNA if h == 5 else "f_lgbm"}
    return m | dict(PUL_LUCHSHIE) | dict(DOP_MODELI)


IMENA_RYADOV = {"f_harj": "HAR-J", "f_xgb": "XGBoost", "f_lgbm": "LightGBM", "f_xgb_opora": "опора XGBoost", "f_harc": "HAR-C", "f_gru": "GRU", "f_lstm": "LSTM", "f_harj_toch": "HAR-J (точная)"}


def stolbcy(col) -> list:
    return [col] if isinstance(col, str) else list(col)


def est(P: pd.DataFrame, col) -> bool:
    """Ряд есть на всех строках среза: столбцы существуют и без пропусков (частичное покрытие М17 молча не считаем)."""
    c = stolbcy(col)
    return all(x in P.columns for x in c) and bool(P[c].notna().all().all()) and len(P) > 0


def ryady_vse(P: pd.DataFrame, h: int) -> dict:
    """Все ряды пула горизонта h (`pravila_p.sostav`), плюс LSTM и HAR-J (точная) — как в 3.5 и 3.6 — с прогнозом на всех строках среза: {имя → столбцы}. Имя — из `IMENA_RYADOV`,
    иначе имя столбца (`f_h5_lgbm`); LightGBM h5 — зёрна (число записки). Гибрид не входит. Это ряды панели горизонта, из которых цепочка строится; диагностические столбцы панели (`_exp`, `_dev`, зёрна) — нет."""
    out = {}
    for c in dict.fromkeys([*PP.sostav(h), *(x for _, x in DOP_MODELI)]):
        col = ZERNA if (c == "f_lgbm" and h == 5) else c
        if est(P, col):
            out[IMENA_RYADOV.get(c, c)] = col
    return out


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
    pan = pd.read_parquet(fajl_paneli(panel_dir, per, h))
    pan = pan[pan["v_m17"]]
    if per == "T2019":
        pan = pan[pan["date"].dt.year == 2019]
    cols = [c for c in dict.fromkeys([*KOLONKI, *PP.sostav(h)]) if c in pan.columns] + (ZERNA if h == 5 else [])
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


def prisvoit_urez(P: pd.DataFrame, U: pd.DataFrame) -> pd.DataFrame:
    """Строки `P` с прогнозом цепочки на урезанном пуле 2026 года (`U`: ticker, date, tp, f, rv, loss) по ключу (ticker, date); ключи, tp и rv обязаны совпасть."""
    m = P.drop(columns="f_gib").merge(U[["ticker", "date", "tp", "f", "rv"]], on=["ticker", "date"], how="left", suffixes=("", "_u"), validate="one_to_one")
    if len(m) != len(P) or m["f"].isna().any() or (m["tp"] != m["tp_u"]).any() or not np.allclose(m["rv"], m["rv_u"], rtol=1e-9, atol=0):
        raise ValueError("ряд на урезанном пуле 2026 года не совпал со строками панели (ключи, tp или rv)")
    return m.drop(columns=["tp_u", "rv_u"]).rename(columns={"f": "f_gib"})


def vse_sreza(kat, imya: str, kat2026=None, panel_dir=PANEL_R, urez=None) -> dict:
    """{(период, h): кадр}: 'full', 'T2019', 'Y2026' (ряд цепочки на 2026 год — из `kat2026`) и 'full2026' = full + Y2026 (второй период, по 03.02.2026).
    `urez` {h: ряд на урезанном пуле 2026 года, 2017 – 03.02.2026}: тогда 'full2026' — число периода на урезанном пуле для всей ленты, а склейка полного пула 2017–2025 со строками 2026 —
    отдельный срез 'full2026s' (подписывается как склейка, за число периода не выдаётся); без `urez` 'full2026' — склейка (как для цепочек без кода пересчёта)."""
    D = {}
    for h in GOR:
        D[("full", h)] = zagruzit(h, "full", kat, imya, panel_dir)
        D[("T2019", h)] = zagruzit(h, "T2019", kat, imya, panel_dir)
        D[("Y2026", h)] = zagruzit(h, "Y2026", kat2026, imya, panel_dir)
        sk = pd.concat([D[("full", h)], D[("Y2026", h)]], ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
        D[("full2026", h)] = sk if urez is None else prisvoit_urez(sk, urez[h])
        if urez is not None:
            D[("full2026s", h)] = sk
    return D


def okno_perioda(per: str) -> tuple:
    """Годы даты прогноза периода (год — по дате прогноза, не цели)."""
    return {"full": (2017, 2025), "full_bez2022": (2017, 2025), "T2019": (2019, 2019), "full2026": (2017, 2026), "full2026s": (2017, 2026)}[per]
