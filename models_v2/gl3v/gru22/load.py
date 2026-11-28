"""Загрузка сохранённых рядов h22 пяти моделей и вспомогательных величин дня d (только чтение).

Кадр модели: date, ticker, tp, y (факт RV цели), f (прогноз) — по зёрнам; даты с годом > 2025 не используются (М17 full: годы даты 2017–2025).
Окна: full — годы даты 2017–2025; dev — год даты ≤ 2021 и t⁺ ≤ 31.12.2021 (толкование (18)).
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from ..common import data
from ..common.m17_series import ROOT, series
from ..kal import calc, pit, spec

H = 22
# модель → ключ ряда `m17_series`: рекомендованные ряды FIX_h22.json (LightGBM T3c3.F3 — 0,928; XGBoost T2U.Kv — 1,075; HAR-J FINAL — 0,914)
KEYS = {"GRU": "gru", "LSTM": "lstm", "LGB": "T3c3.F3", "HARJ": "t1_final", "XGB": "T2U.Kv"}
MODELS = tuple(KEYS)
KAL_NAME = {"GRU": "GRU", "LSTM": "LSTM", "LGB": "LGBF3", "HARJ": "HARJ", "XGB": "XGBU"}  # имя модели в KAL_OSN.csv
DEV_END = pd.Timestamp("2021-12-31")
LAST_YEAR = 2025
KAL_OSN = ROOT / "docs/otchety/gl3v/KAL/KAL_OSN.csv"


def window(df: pd.DataFrame, w: str) -> pd.DataFrame:
    """Строки окна `w` (full | dev)."""
    y = df["date"].dt.year
    m = (y >= 2017) & (y <= LAST_YEAR)
    if w == "dev":
        m &= (y <= 2021) & (df["tp"] <= DEV_END)
    elif w != "full":
        raise ValueError(w)
    return df[m]


def _frames(model: str) -> tuple[list, list]:
    key = KEYS[model]
    fr = calc.load_frames(key, H)
    paths = next(s for s in series() if s.key == key).load(H)[1]
    out = []
    for d in fr:
        d = d.rename(columns={"rv": "y"})
        d = d[(d["date"].dt.year <= LAST_YEAR) & (d["y"] > 0)].sort_values(["ticker", "date"]).reset_index(drop=True)
        out.append(d[["date", "ticker", "tp", "y", "f"]])
    return out, paths


def load_all() -> tuple[dict, list]:
    """{модель: [кадры по зёрнам]} и список файлов входа; ключи (date, ticker) всех пяти моделей приводятся к общему набору (число отброшенных — в `DROPPED`)."""
    fr, paths = {}, []
    for m in MODELS:
        fr[m], p = _frames(m)
        paths += list(p)
    idx = None
    for m in fr:
        for d in fr[m]:
            i = pd.MultiIndex.from_frame(d[["date", "ticker"]])
            idx = i if idx is None else idx.intersection(i)
    n0 = {m: len(fr[m][0]) for m in fr}
    for m in fr:
        fr[m] = [d[pd.MultiIndex.from_frame(d[["date", "ticker"]]).isin(idx)].reset_index(drop=True) for d in fr[m]]
    DROPPED.update({m: n0[m] - len(fr[m][0]) for m in fr})
    return fr, paths


DROPPED: dict = {}


def aux() -> pd.DataFrame:
    """Известное на конец даты d: rv_d0, rv_m0 (среднее RV 22 сессий до d включительно) и ln rv_m0; только годы ≤ 2025."""
    P = data.load("full")[["date", "ticker", "rv_d0", "rv_m0"]]
    P = P[P["date"].dt.year <= LAST_YEAR].sort_values(["ticker", "date"]).reset_index(drop=True)
    P["lm"] = np.log(P["rv_m0"].where(P["rv_m0"] > 0))
    return P


def kl1(df: pd.DataFrame, model: str, lead_days: int = 0) -> np.ndarray:
    """Множитель КЛ1 (kal.pit) строкам кадра; lead_days > 0 — мутант «пул с будущим» (запросная дата сдвинута вперёд)."""
    df = df.rename(columns={"y": "rv"})  # kal.pit ждёт столбец rv
    if lead_days == 0:
        return pit.factor(df, "KL1")
    n, s = pit._closed([df], pit._x1, pit._dates(df["date"]) + np.timedelta64(lead_days, "D"))
    return pit._from_sums("KL1", n, s)


def apply_kl1(df: pd.DataFrame, model: str, lead_days: int = 0) -> pd.DataFrame:
    """Кадр с f·c; для GRU/LSTM — через `calc.calibrate` (проверка «поправка не включена»), для остальных — диагностически напрямую."""
    if lead_days == 0 and model in ("GRU", "LSTM"):
        c = spec.cell(model, H)
        k = calc.calibrate(df.rename(columns={"y": "rv"}), "KL1", c)
        return df.assign(f=k["f"].to_numpy(), c=k["c"].to_numpy())
    c = kl1(df, model, lead_days)
    return df.assign(f=df["f"].to_numpy(float) * c, c=c)


def inputs_sha(paths: list) -> str:
    """sha256 списка «путь:sha файла» по входам (ряды, KAL_OSN, файлы панели)."""
    ps = set(paths) | {KAL_OSN, data.FEATURES_DISS}
    lines = sorted(f"{p.relative_to(ROOT)}:{hashlib.sha256(p.read_bytes()).hexdigest()}" for p in ps)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()
