"""HARJ-GLAVA3: общие ключи семи моделей (таблица 3.8, MET_SPEC.md п. 3) и числа предыдущей версии HAR-J (таблица 3.2). Только чтение чужих файлов и импорт `tab3`.
Общие ключи — пересечение ключей (дата прогноза ≤ 2025-12-31, бумага) семи рядов снимка `TAB3_SNAPSHOT.json` (HAR-J снимка — версия UPR*, не K11.Jl15), строгая сверка факта RV делает `tab3.metr.align`."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from models_v2.gl3v.tab3 import calc, metr, snap as SN, spec as TS

from . import g3_konst as K

PREV_CSV = TS.TAB / "TAB_ITOG_3.2.csv"


def common_keys() -> dict:
    """{h: MultiIndex (date, ticker)} общих ключей семи моделей снимка tab3 (даты прогноза 2017–2025, rv > 0)."""
    snap = SN.read()
    out = {}
    for h in K.HORIZONS:
        frames = {m: calc.frames_of(calc.version_of(snap, m, h)) for m in TS.MODELS}
        keys, _ = metr.align(frames)
        out[h] = pd.MultiIndex.from_arrays([pd.to_datetime(keys["date"]), keys["ticker"]], names=["date", "ticker"])
    return out


def keys_sha(ck: dict) -> dict:
    """sha256 отсортированных ключей по h — след входа в тексте."""
    return {h: hashlib.sha256(np.asarray(sorted(zip(ix.get_level_values(0).strftime("%Y-%m-%d"), ix.get_level_values(1)))).tobytes()).hexdigest() for h, ix in ck.items()}


def on_keys(fr: pd.DataFrame, keys: pd.MultiIndex) -> pd.DataFrame:
    """Строки кадра, ключ (date, ticker) которых входит в `keys`."""
    ix = pd.MultiIndex.from_arrays([pd.to_datetime(fr["date"]), fr["ticker"]])
    return fr[ix.isin(keys)].reset_index(drop=True)


def prev_version() -> dict:
    """Предыдущая принятая версия HAR-J (tab3: UPR11.HJ1.R9 / UPR11.HJ5.S1 / UPR8.HJ22.N1, КЛ0, М17 на своих ключах) — столбец «исправленный» `TAB_ITOG_3.2.csv`.
    {h: {'2017': число, ..., '2025': число, 'avg': М17 full версии}}; строка среднего и годы без числа — NaN."""
    d = pd.read_csv(PREV_CSV, dtype={"строка": str})
    out = {}
    for h in K.HORIZONS:
        x = d[d["столбец"] == f"QLIKE H = {h}"].set_index("строка")["исправленный"]
        out[h] = {str(y): float(x[str(y)]) for y in K.YEARS} | {"avg": float(x["Среднее 2017-2025"])}
    return out
