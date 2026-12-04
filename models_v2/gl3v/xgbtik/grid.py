"""Сетка настройки: K точек латинского гиперкуба по семи параметрам (все, кроме n_estimators), зерно 2811.

Файл SETKA.csv пишется один раз до счёта; ячейки читают точки только из него (с проверкой диапазонов таблицы 2.6).
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .consts import GRID_PARAMS, GRID_SEED, K_POINTS, NS, RANGES, SETKA


def lhs_points(k: int = K_POINTS, seed: int = GRID_SEED) -> list:
    """k точек: у каждого параметра по одной точке в каждой из k равных страт диапазона (случайный порядок, равномерно внутри страты)."""
    rng = np.random.default_rng(seed)
    cols = {}
    for name in GRID_PARAMS:
        u = (rng.permutation(k) + rng.random(k)) / k
        lo, hi = RANGES[name]
        cols[name] = [3 + min(int(x * 6), 5) if name == "max_depth" else round(lo + float(x) * (hi - lo), 6) for x in u]
    return [{n: cols[n][i] for n in GRID_PARAMS} for i in range(k)]


def check_params(p: dict, n: int | None = None) -> None:
    """Каждое значение внутри диапазона таблицы 2.6; n — число деревьев (500–2000). Иначе ValueError."""
    for name in GRID_PARAMS:
        lo, hi = RANGES[name]
        if not (lo <= p[name] <= hi):
            raise ValueError(f"{name}={p[name]} вне диапазона таблицы 2.6 [{lo}, {hi}]")
    if n is not None and not (RANGES["n_estimators"][0] <= n <= RANGES["n_estimators"][1]):
        raise ValueError(f"n_estimators={n} вне диапазона таблицы 2.6")


def write_setka(path: Path = SETKA) -> None:
    """Пишет SETKA.csv; существующий файл не перезаписывается (набор один на все ячейки)."""
    if path.exists():
        raise FileExistsError(path)
    pts = lhs_points()
    for p in pts:
        check_params(p)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["point"] + list(GRID_PARAMS))
        for i, p in enumerate(pts):
            w.writerow([i] + [p[n] for n in GRID_PARAMS])


def read_setka(path: Path = SETKA) -> list:
    """Точки из SETKA.csv (порядок строк), проверенные на диапазоны; n_estimators задаётся отдельно (NS)."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    pts = [{"max_depth": int(r["max_depth"]), **{n: float(r[n]) for n in GRID_PARAMS if n != "max_depth"}} for r in rows]
    for p in pts:
        check_params(p, max(NS))
    return pts
