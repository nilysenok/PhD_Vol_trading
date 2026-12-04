"""Лист Р (разложение пути XGBoost h5): чистое ядро — потери ряда, общие строки узлов, М17 по окнам, лестницы вкладов и тождество.

Без чтения файлов и без обучения: вход — кадры (date, ticker, rv, f) и наборы ключей окон; выход — числа. Определение М17 — одно, `common.m17`;
D1 — `common.evalq.d1`; QLIKE — `evalq.qlike`. Потери зёрен усредняются (№ 221 а, 222 а), не прогнозы и не первое зерно.
Импорты только абсолютные: тесты подкладывают мутанты как копии этого файла во временном каталоге.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17

FIRST, LAST = 2017, 2025
TOL_ID = 1e-9  # допуск тождества «сумма вкладов = полный путь»
WINDOW_ORDER = ("dev", "full", "full_strict", "y2225")
WINDOW_YEARS = {"dev": tuple(range(2017, 2022)), "full": tuple(range(2017, 2026)), "full_strict": tuple(range(2017, 2026)), "y2225": tuple(range(2022, 2026))}
WINDOW_NOTE = {"dev": "dev: дата цели t⁺ ≤ 31.12.2021 (строгое окно, ключи dev-панели)", "full": "full (основное): даты прогноза 2017–2025, включая 85 пар с целью в январе 2026",
               "full_strict": "full строгое: дата цели t⁺ ≤ 31.12.2025", "y2225": "2022–2025 (справочно): годы даты прогноза 2022–2025"}


COUNTERFACT = "контрфактически: в диссертации не применялась"  # КЛ1 у печатного ряда (узел 0)


class TargetMismatch(Exception):
    """Цель rv у рядов не совпала на общих строках."""


class IdentityError(Exception):
    """Сумма вкладов шагов не равна полному пути."""


def node_loss(frames: list) -> pd.DataFrame:
    """Потери ряда на собственных строках: кадры зёрен -> индекс (date, ticker), столбцы rv, loss; loss — среднее ПОТЕРЬ по зёрнам на пересечении ключей зёрен.
    Строки с rv ≤ 0 и вне 2017–2025 отброшены (как `evalq.align` и `stat.core.clip_frames`); прогноз обязан быть конечным и > 0."""
    cols = []
    for f in frames:
        d = f[["date", "ticker", "rv", "f"]].copy()
        d["date"] = pd.to_datetime(d["date"])
        d = d[(d["rv"] > 0) & d["date"].dt.year.between(FIRST, LAST)]
        if d.duplicated(["date", "ticker"]).any():
            raise TargetMismatch("дубли ключей в кадре зерна")
        if not (np.isfinite(d["f"]).all() and (d["f"] > 0).all()):
            raise TargetMismatch("прогноз не конечен или ≤ 0")
        cols.append(d.set_index(["date", "ticker"]).sort_index())
    idx = cols[0].index
    for d in cols[1:]:
        idx = idx.intersection(d.index)
    rv = cols[0].loc[idx, "rv"].to_numpy()
    for d in cols[1:]:
        if not np.allclose(d.loc[idx, "rv"].to_numpy(), rv, rtol=1e-9, atol=0):
            raise TargetMismatch("цель rv у зёрен не совпала")
    loss = np.mean([evalq.qlike(d.loc[idx, "rv"].to_numpy(), d.loc[idx, "f"].to_numpy()) for d in cols], axis=0)
    return pd.DataFrame({"rv": rv, "loss": loss}, index=idx)


def wide(losses: dict) -> pd.DataFrame:
    """Таблица потерь на общих строках всех рядов (пересечение ключей); столбцы rv, year и по столбцу на ряд. Цель обязана совпасть (rtol 1e-9), иначе TargetMismatch."""
    names = list(losses)
    idx = None
    for n in names:
        idx = losses[n].index if idx is None else idx.intersection(losses[n].index)
    idx = idx.sort_values()
    rv = losses[names[0]].loc[idx, "rv"].to_numpy()
    out = pd.DataFrame({"rv": rv}, index=idx)
    out["year"] = idx.get_level_values("date").year
    for n in names:
        if not np.allclose(losses[n].loc[idx, "rv"].to_numpy(), rv, rtol=1e-9, atol=0):
            raise TargetMismatch(f"{n}: цель rv не совпала с {names[0]} на общих строках")
        out[n] = losses[n].loc[idx, "loss"].to_numpy()
    return out


def add_columns(W: pd.DataFrame, losses: dict) -> pd.DataFrame:
    """Потери рядов (например, отдельных зёрен) на общих строках W, без изменения самих общих строк: у каждого ряда ключи W обязаны быть, цель rv — совпасть.
    Возвращает копию W с добавленными столбцами; нет ключа — TargetMismatch (строки не добавляются и не отбрасываются молча)."""
    out = W.copy()
    for n, L in losses.items():
        if not W.index.isin(L.index).all():
            raise TargetMismatch(f"{n}: нет части общих строк")
        if not np.allclose(L.loc[W.index, "rv"].to_numpy(), W["rv"].to_numpy(), rtol=1e-9, atol=0):
            raise TargetMismatch(f"{n}: цель rv не совпала с общими строками")
        out[n] = L.loc[W.index, "loss"].to_numpy()
    return out


def half_range(vals: list) -> float:
    """Полуразмах значений (max − min) / 2 между зёрнами; меньше двух значений — NaN (разброс не оценён)."""
    v = [x for x in vals if not pd.isna(x)]
    return (max(v) - min(v)) / 2.0 if len(v) >= 2 else float("nan")


def within_noise(delta: float, thr: float) -> bool:
    """Вклад шага в пределах разброса зёрен: |вклад| строго меньше порога (полуразмах зёрен большего из двух узлов). Порог не оценён (NaN) — False."""
    return bool(not pd.isna(thr) and abs(delta) < thr)


def rows_of(W: pd.DataFrame, window: str, keysets: dict) -> pd.DataFrame:
    """Строки окна: ключи окна (если заданы) и годы окна."""
    ks = keysets.get(window)
    sub = W if ks is None else W[W.index.isin(ks)]
    return sub[sub["year"].isin(WINDOW_YEARS[window])]


def m17_in(W: pd.DataFrame, col: str, window: str, keysets: dict) -> tuple:
    """(М17 столбца в окне, число строк окна). Бумаг не 17 — отказ `m17.M17Refusal` (бумаги не исключаются)."""
    sub = rows_of(W, window, keysets)
    T = m17.per_ticker(sub.reset_index(), [col], WINDOW_YEARS[window])
    return float(m17.m17(T)[col]), int(len(sub))


def d1_in(W: pd.DataFrame, col: str, window: str, keysets: dict) -> float:
    """D1 (среднее годовых пул-QLIKE, `evalq.d1`) столбца в окне."""
    sub = rows_of(W, window, keysets)
    return float(evalq.d1(sub, [col], WINDOW_YEARS[window])[col])


def ladder(vals: dict, seq: list, all_ids=()) -> dict:
    """Лестница вкладов: seq — [(узел, столбец)] от начала до конца пути; вклад шага = М17(узла) − М17(предыдущего узла) (отрицательный — улучшение).
    Доля пути = 100·вклад/полный путь, где полный путь = М17(конец) − М17(начало). Сумма вкладов обязана равняться полному пути (1e-9), иначе IdentityError.
    `all_ids` — перечень всех узлов: пропущенные между соседями (нет ряда) пишутся в шаг как объединённые."""
    start, end = vals[seq[0][1]], vals[seq[-1][1]]
    total = end - start
    steps = []
    for i in range(1, len(seq)):
        (pid, pc), (cid, cc) = seq[i - 1], seq[i]
        delta = vals[cc] - vals[pc]
        steps.append({"ot": pid, "k": cid, "col_ot": pc, "col_k": cc, "m17_ot": vals[pc], "m17_k": vals[cc], "delta": delta,
                      "dolya": 100.0 * delta / total if total != 0 else float("nan"), "otn": 100.0 * delta / vals[pc],
                      "skipped": [j for j in all_ids if pid < j < cid]})
    resid = math.fsum(s["delta"] for s in steps) - total
    if abs(resid) > TOL_ID:
        raise IdentityError(f"сумма вкладов {math.fsum(s['delta'] for s in steps):.12f} ≠ полный путь {total:.12f}")
    return {"steps": steps, "total": total, "residual": resid, "start": start, "end": end}


def sequences(cols_a: dict, cols_b: dict, present: list, first: int = 0, last: int = 7) -> dict:
    """Последовательности двух лестниц по присутствующим узлам. A: узел 0 … узел 7 как записано (калибровка последним шагом).
    B («калибровка первой»): начало — узел 0 без калибровки, затем тот же узел 0 с КЛ1, далее узлы с КЛ1. Нужны оба конца пути."""
    if first not in present or last not in present:
        raise ValueError("нет ряда конца или начала пути")
    ids = sorted(present)
    return {"A": [(i, cols_a[i]) for i in ids],
            "B": [(first, cols_a[first])] + [(i, cols_b[i]) for i in ids]}
