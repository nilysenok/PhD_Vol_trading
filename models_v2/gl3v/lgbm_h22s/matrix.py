"""Матрица признаков ступени: панель dev (`lgbm_h22n.panel.build_panel`, строки t⁺ ≤ 31.12.2021), столбцы по `define.plan`, медианная подстановка и пары h22 — как `panel.build_matrix`.

Преобразование считается на ряде ДАТ (значение внешнего столбца одно у всех бумаг на дату; проверяется), окна — назад от дня d по сессиям (различные даты панели dev), затем ряд возвращается строкам по дате.
Ступень «ID» (тождество) обязана дать матрицу `panel.build_matrix` побитно (известный ответ).
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h22n import panel as P
from models_v2.gl3v.lgbm_h22s import define as D
from models_v2.gl3v.t3 import core


def date_level(panel: pd.DataFrame, names: list) -> pd.DataFrame:
    """Ряды дат (индекс — отсортированные различные даты панели): по одному значению на дату; различие значений у бумаг одной даты — отказ."""
    g = panel.groupby("date")[names]
    if (g.nunique(dropna=False) > 1).any().any():
        raise SystemExit("отказ: у внешнего столбца разные значения у бумаг одной даты")
    return g.first().sort_index()


def apply_plan(panel: pd.DataFrame, outs: list) -> pd.DataFrame:
    """Добавляет в панель выходные столбцы, отличные от исходных; исходные собственные и «как есть» берутся из панели."""
    need = [o for o in outs if not (o.feat == "raw" and o.shift == 0)]
    if not need:
        return panel
    dl = date_level(panel, sorted({o.src for o in need}))
    new = {o.name: D.derive(dl[o.src], o).reindex(panel["date"]).to_numpy() for o in need}
    return pd.concat([panel, pd.DataFrame(new, index=panel.index)], axis=1)


def build(root, stage: str, log: list | None = None) -> tuple:
    """(pr, X, y, cols): как `panel.build_matrix`, столбцы — по плану ступени."""
    panel = P.build_panel(root, log)
    outs = D.plan(stage, data.feature_names("diss"))
    panel = apply_plan(panel, outs)
    cols = [o.name for o in outs]
    data._median_fill(panel, cols)
    pr = data.pairs(panel, P.H, "O").reset_index(drop=True)
    core.assert_no_harj(cols)
    X = np.nan_to_num(pr[cols].to_numpy(float), nan=0.0, posinf=0.0, neginf=0.0)
    P.guard(pr)
    return pr, X, np.log(pr["y"].to_numpy(float) + core.EPS), cols


def rows_sha(pr: pd.DataFrame) -> str:
    """sha256 строк пар (бумага, дата, цель) — одни и те же у всех ступеней."""
    return hashlib.sha256(pd.util.hash_pandas_object(pr[["ticker", "date", "y"]], index=False).to_numpy().tobytes()).hexdigest()


def matrix_sha(X: np.ndarray, y: np.ndarray, cols: list) -> str:
    """sha256 матрицы ступени: имена столбцов, значения X и цель (ключ кэша обучений, Д5)."""
    h = hashlib.sha256("|".join(cols).encode())
    h.update(np.ascontiguousarray(X).tobytes())
    h.update(np.ascontiguousarray(y).tobytes())
    return h.hexdigest()
