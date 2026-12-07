"""Слой `S`: ln F′ = (1 − w)·ln F + w·ln f, один вес на дату по закрытым парам (механика слоя «срез»: `lgbm_h22a.layers.Pairs`, сетка `GW`, порог `MINP`).

Чистые функции над массивами, файлов не читают. Закрытые пары даты d — строки с t⁺ ≤ d (`make_pairs`: тест 2019 — замороженные на D_STAR).
Вложение: w = 0 возвращает входной ряд побитно. Закрытие пар вынесено в `make_pairs`, чтобы тесты подменяли его мутантом (режимов «как было с ошибкой» нет).
"""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.common import evalq
from models_v2.gl3v.lgbm_h22a import layers as Ly
from models_v2.gl3v.lgbm_h5a import layer as H5

GRID = Ly.GW
MINP = Ly.MINP


def make_pairs(date: np.ndarray, tp: np.ndarray, y: np.ndarray, frozen: bool = False) -> Ly.Pairs:
    """Закрытые пары: строка даты d видит пары с t⁺ ≤ d (frozen — только t⁺ ≤ D_STAR)."""
    return H5.make_pairs(date, tp, y, frozen)


def mix(F: np.ndarray, f: np.ndarray, w) -> np.ndarray:
    """exp((1 − w)·ln F + w·ln f); строки с w = 0 или без конечной опоры — F побитно."""
    F, f = np.asarray(F, float), np.asarray(f, float)
    w = np.broadcast_to(np.asarray(w, float), F.shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        lo = (1.0 - w) * np.log(F) + w * np.log(f)
    return np.where((w != 0) & np.isfinite(f), np.exp(lo), F)


def weights(date, tp, rv, F, f, frozen: bool = False, grid=GRID) -> tuple:
    """(w на строку, число закрытых пар). Пул — QLIKE строк с RV > 0 и конечными F, f; меньше MINP пар — w = 0; ничья — меньший w."""
    date = np.asarray(date, "datetime64[ns]")
    tp = np.asarray(tp, "datetime64[ns]")
    y, F, f = np.asarray(rv, float), np.asarray(F, float), np.asarray(f, float)
    ok = np.isfinite(y) & (y > 0) & np.isfinite(F) & (F > 0) & np.isfinite(f) & (f > 0)
    pr = make_pairs(date, tp, y, frozen)
    n, y1 = pr.csum(ok.astype(float)), np.where(ok, y, 1.0)
    C = np.column_stack([pr.csum(np.where(ok, evalq.qlike(y1, np.where(ok, mix(F, f, v), 1.0)), 0.0)) for v in grid])
    w = np.where(n >= MINP, np.asarray(grid, float)[np.argmin(C, axis=1)], 0.0)
    return w, n


def apply(date, tp, rv, F, f, frozen: bool = False) -> tuple:
    """(F′, w): слой на одном ряде."""
    w, _ = weights(date, tp, rv, F, f, frozen)
    return mix(F, f, w), w
