"""Правила листа, записанные в карточках до счёта: исключение задетых пар IRAO, правило настроек под малую выборку, сосед по алфавиту, PIT-границы шага.

Правило IRAO — слова владельца: «Данные IRAO: список задетых пар в ветке gl3-v-harj, docs/plany/harj/DEFEKT/PARY.csv»: 23 пары h22 исключаются из ОБУЧЕНИЯ, строки оценки не меняются.
Правило малой выборки (H22-40, одно, без перебора): листьев 4; min_child_samples = max(20, ⌈0,05 · n_fit⌉); остановка по L2 на блоке Y−1 той же бумаги (терпение 50), потолок 1471 (H22-41: 50).
После регистрации карточек файл не правится (ключ рядов включает его sha).
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.t3 import core, eng

H, SEEDS, YEARS = 22, (42, 43, 44), (2017, 2018, 2019, 2020, 2021)
PARY = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj/docs/plany/harj/DEFEKT/PARY.csv")
PARY_SHA = "e8336ce71a63ca6b4d9afa254e90d628eb0030cf5c8edeb2b145bf7f43f95784"
N_PAIRS = 23
LEAVES, MC_MIN, MC_FRAC = 4, 20, 0.05
CAP = {"H40": 1471, "H42": 1471, "H41": 50}  # потолок числа деревьев модели бумаги (H22-41 — усадка)
GLOBAL = ("F3x", "MONx")  # общие модели с исключением IRAO (база с исключением; F3x — init_score H22-41)
TICK = ("H40", "H41", "H42")


def read_pairs(path: Path = PARY, sha: str | None = PARY_SHA) -> pd.DataFrame:
    """Задетые пары горизонта 22 (бумага, дата t). sha файла по байтам обязан совпасть с записанным — до разбора строк; число пар — 23."""
    raw = Path(path).read_bytes()
    if sha is not None and hashlib.sha256(raw).hexdigest() != sha:
        raise SystemExit("отказ: sha256 PARY.csv не совпал с записанным в REGISTR.md; строки не разбирались")
    d = pd.read_csv(Path(path))
    d = d[d["горизонт"] == H]
    out = pd.DataFrame({"ticker": d["бумага"].to_numpy(), "date": pd.to_datetime(d["дата_t"]).to_numpy()})
    if sha is not None and len(out) != N_PAIRS:
        raise SystemExit(f"отказ: в PARY.csv {len(out)} пар h22, записано {N_PAIRS}")
    return out


def defect_mask(pr: pd.DataFrame, pairs: pd.DataFrame) -> np.ndarray:
    """Маска строк пар (ticker, date), задетых дефектом. Только ключ; цель и признаки не смотрятся."""
    key = set(zip(pairs["ticker"], pd.to_datetime(pairs["date"])))
    return np.fromiter(((t, d) in key for t, d in zip(pr["ticker"], pr["date"])), bool, len(pr))


def drop_defect(idx: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Индексы обучения без задетых пар. Применяется ТОЛЬКО к fit (не к блоку остановки и не к тесту)."""
    idx = np.asarray(idx)
    return idx[~mask[idx]]


def min_child(n_fit: int) -> int:
    """min_child_samples = max(20, ⌈0,05 · n_fit⌉)."""
    return max(MC_MIN, int(math.ceil(MC_FRAC * n_fit - 1e-12)))


def small_params(base: dict, n_fit: int, cap: int) -> dict:
    """Параметры модели бумаги: F3 из json (`base` = eng._params) + листьев 4, min_child_samples по формуле, потолок деревьев cap."""
    return {**base, "num_leaves": LEAVES, "min_child_samples": min_child(n_fit), "n_estimators": int(cap), "metric": "l2"}  # у спецификации F3 metric = qlike → "None"; карточка: остановка по L2


def neighbor(tickers) -> dict:
    """Сосед по алфавиту: бумага i → следующая по алфавиту, последняя → первая. Модель соседа применяется к строкам бумаги i (контроль «чужой бумаги»)."""
    t = sorted(tickers)
    return {t[i]: t[(i + 1) % len(t)] for i in range(len(t))}


def check_window(pr: pd.DataFrame, fit, es, test, Y: int) -> None:
    """PIT-границы шага: fit — t⁺ ≤ 31.12.(Y−2); блок остановки — даты года Y−1 и t⁺ ≤ 31.12.(Y−1); тест — год Y; наборы не пересекаются."""
    if len(fit) and pr.loc[fit, "tp"].max() > pd.Timestamp(Y - 2, 12, 31):
        raise ValueError(f"шаг {Y}: в обучении пара с t⁺ после 31.12.{Y - 2}")
    if len(es) and (pr.loc[es, "tp"].max() > pd.Timestamp(Y - 1, 12, 31) or not (pr.loc[es, "date"].dt.year == Y - 1).all()):
        raise ValueError(f"шаг {Y}: блок остановки не из года {Y - 1} или не закрыт к 31.12.{Y - 1}")
    if not (pr.loc[test, "date"].dt.year == Y).all():
        raise ValueError(f"шаг {Y}: тест не год {Y}")
    if np.intersect1d(fit, es).size or np.intersect1d(fit, test).size or np.intersect1d(es, test).size:
        raise ValueError(f"шаг {Y}: наборы fit / es / test пересекаются")


def split(pr: pd.DataFrame, Y: int, spec: dict) -> tuple:
    """(fit, es, test) закрытого P-деления F3 (`eng.make_split`, esy 1)."""
    fit, es, test, _ = eng.make_split(pr, Y, spec)
    check_window(pr, fit, es, test, Y)
    return fit, es, test


def base_params(spec: dict, seed: int, Y: int, n: int) -> dict:
    """Параметры F3 шага (json, gbdt, n_jobs 1, детерминизм) с числом деревьев n."""
    return eng._params(spec, H, seed, Y, int(n))


EPS = core.EPS
