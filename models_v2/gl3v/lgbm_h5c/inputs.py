"""Входы листа: панель dev (`lgbm_h5b.panel`, фильтр даты при чтении), таблица признаков h1 (vol20, vol60, lx, lx5), маска задетых пар IRAO, сдвиг-контроль, сосед по алфавиту.

Признаки h1 подключаются по дате строки d (не по t⁺). Пустые значения остаются пустыми. Маска IRAO — пары (бумага, дата t) горизонта 5 из PARY.csv (только чтение); все 23 обязаны найтись в панели.
"""
from __future__ import annotations

import hashlib
from typing import NamedTuple

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h1a import feats as H1F, shift as H1S
from models_v2.gl3v.lgbm_h5b import panel
from models_v2.gl3v.lgbm_h5c import spec


class World(NamedTuple):
    P: pd.DataFrame  # панель 17 бумаг dev (date, ticker, rv, rv_pit, …)
    pr: pd.DataFrame  # пары h5 (шкала О)
    X15: np.ndarray  # 15 входов GF175
    y: np.ndarray  # ln(RV + 1e-10)
    F: pd.DataFrame  # date, ticker, vol20, vol60, lx, lx5


def load_features(paths, log: list | None = None) -> pd.DataFrame:
    """Таблица признаков h1: строки date ≤ 2021-12-31 (фильтр при чтении); дубль ключа или пустая таблица — отказ."""
    F = panel.read_filtered(spec.FEATS, ["date", "ticker"] + list(spec.BOTH), log)
    if len(F) == 0 or F.duplicated(["date", "ticker"]).any():
        raise SystemExit("отказ: таблица признаков h1 пуста или с дублями ключа")
    return F


def world(paths, log: list | None = None) -> World:
    P = panel.build_panel(paths, log)
    pr, X, y, _ = panel.build_matrix(P)
    return World(P, pr, X, y, load_features(paths, log))


def defect_pairs(log: list | None = None, path=spec.DEFECT) -> pd.DataFrame:
    """Строки PARY.csv горизонта 5: ticker, date (дата t)."""
    d = pd.read_csv(path)
    (panel.READS if log is None else log).append({"file": str(path), "bound": "PARY.csv, h = 5", "rows": int(len(d))})
    d = d[d["горизонт"] == spec.H].rename(columns={"бумага": "ticker", "дата_t": "date"})[["ticker", "date"]]
    d["date"] = pd.to_datetime(d["date"])
    return d.reset_index(drop=True)


def defect_mask(pr: pd.DataFrame, pairs: pd.DataFrame | None = None) -> np.ndarray:
    """Булева маска строк пар pr = задетые пары IRAO; ровно N_DEFECT пар и все найдены, иначе отказ."""
    pairs = defect_pairs() if pairs is None else pairs
    if len(pairs) != spec.N_DEFECT or set(pairs["ticker"]) != {spec.DEFECT_TICKER}:
        raise SystemExit(f"отказ: в PARY.csv для h5 {len(pairs)} пар (ожидалось {spec.N_DEFECT}, бумага {spec.DEFECT_TICKER})")
    key = set(zip(pairs["ticker"], pairs["date"]))
    m = np.fromiter(((t, d) in key for t, d in zip(pr["ticker"], pr["date"])), bool, len(pr))
    if int(m.sum()) != len(pairs):
        raise SystemExit(f"отказ: найдено {int(m.sum())} из {len(pairs)} задетых пар в панели")
    if pr.loc[m, "date"].max() >= pd.Timestamp("2017-01-01"):
        raise SystemExit("отказ: задетая пара в окне оценки (2017+)")
    return m


def extra_matrix(pr: pd.DataFrame, F: pd.DataFrame, names: tuple, control: str | None) -> np.ndarray:
    """Столбцы признаков h1 строк пар (по дате d); контроль S — циклический сдвиг на LAG строк внутри бумаги."""
    Z = H1F.attach(pr, F, list(names))
    return H1S.cyclic_shift(pr, Z, spec.LAG) if control == "S" else Z


def neighbor(ticker: str) -> str:
    """Сосед по алфавиту (следующий в `data.TICKERS`, по кругу): контроль «чужая бумага»."""
    T = data.TICKERS
    return T[(T.index(ticker) + 1) % len(T)]


def sha_files(paths, extra: tuple = ()) -> str:
    """Д5: хэш входов — панель, pit_v3, json h5, config (`panel.data_sha`) + таблица признаков h1 + PARY.csv."""
    h = hashlib.sha256(panel.data_sha(paths).encode())
    for p in (spec.FEATS, spec.DEFECT) + tuple(extra):
        h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode())
    return h.hexdigest()
