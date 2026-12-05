"""Статистики гиперпараметров версии по ячейкам: min–max, самое частое значение, диапазоны таблицы 2.6, угол сетки, определение сетки.

Единица счёта — якорь: точка сетки и n_estimators общие для бумаг (проверка: у всех бумаг пары (h, якорь) значения совпали); у ступени без общей точки
единица — ячейка (бумага, якорь), и это пишется в таблице. Самое частое значение при равенстве — меньшее.
"""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

from . import grid
from .consts import GRID_PARAMS, NS, RANGES
from .tabl_cells import all_meta, is_common
from .tabl_cfg import GRIDS, TOL_ABS, TOL_REL

PARAMS = GRID_PARAMS + ("n_estimators",)
CORNER_SIDE = {"max_depth": "lo", "learning_rate": "lo", "subsample": "lo", "colsample_bytree": "lo",
               "min_child_weight": "hi", "reg_alpha": "hi", "reg_lambda": "hi"}  # точка «самая регуляризованная» — край диапазона в сторону регуляризации


def value(meta: dict, name: str):
    return meta["n_estimators"] if name == "n_estimators" else meta["params"][name]


def inside(v, name: str) -> bool:
    lo, hi = RANGES[name]
    return lo <= v <= hi


def same(a, b) -> bool:
    return math.isclose(a, b, rel_tol=TOL_REL, abs_tol=TOL_ABS)


def at_edge(v, name: str) -> bool:
    return any(same(v, b) for b in RANGES[name])


def reps(cells: dict, h: int) -> dict:
    """{единица счёта: мета}: якорь (общая точка, значения у всех бумаг совпали) или (бумага, якорь)."""
    common, out = is_common(cells), {}
    for (hh, y), row in cells.items():
        if hh != h:
            continue
        if not common:
            out.update({(t, y): m for t, m in row.items()})
            continue
        first = next(iter(row.values()))
        for t, m in row.items():
            if [value(m, n) for n in PARAMS] != [value(first, n) for n in PARAMS]:
                raise ValueError(f"h{h} {y}: точка не общая — {t} отличается от остальных")
        out[y] = first
    return out


def stats(vals: list, name: str) -> dict:
    """min, max, самое частое (при равенстве меньшее) и его частота, число единиц, внутри диапазона, на границе."""
    cnt = Counter(vals)
    top = max(cnt.values())
    return {"min": min(vals), "max": max(vals), "mode": min(v for v, c in cnt.items() if c == top), "mode_n": top, "n": len(vals),
            "inside": sum(inside(v, name) for v in vals), "edge": sum(at_edge(v, name) for v in vals)}


def pairs_inside(cells: dict) -> tuple:
    """(пар внутри, всего пар, список вне): пара (h, якорь) внутри, если все восемь параметров у всех её моделей внутри диапазонов."""
    bad = [k for k, row in cells.items() if not all(inside(value(m, n), n) for m in row.values() for n in PARAMS)]
    return len(cells) - len(bad), len(cells), sorted(bad)


def corner() -> dict:
    return {n: RANGES[n][int(s == "hi")] for n, s in CORNER_SIDE.items()}


def is_corner(m: dict) -> bool:
    return all(same(m["params"][n], b) for n, b in corner().items())


def corner_counts(rep: dict) -> dict:
    """По единицам счёта: точка-угол, n_estimators на нижней границе, обе вместе."""
    lo = RANGES["n_estimators"][0]
    c = [is_corner(m) for m in rep.values()]
    n = [m["n_estimators"] == lo for m in rep.values()]
    return {"corner": sum(c), "n_lo": sum(n), "both": sum(a and b for a, b in zip(c, n)), "units": len(c)}


def detect_grid(cells: dict, grids: dict = GRIDS):
    """Сетка ступени: файл, где у каждой ячейки точка `point` даёт её параметры; n_estimators ∈ NS. Ни одна не подошла — None (значения не из сетки)."""
    for name, path in grids.items():
        if not Path(path).exists():
            continue
        try:
            pts = grid.read_setka(Path(path))
        except ValueError:
            continue
        if all(_matches(m, pts) for m in all_meta(cells)):
            idx = [i for i, p in enumerate(pts) if all(same(p[n], b) for n, b in corner().items())]
            return {"name": name, "file": Path(path), "k": len(pts), "corner_index": idx[0] if idx else None}
    return None


def _matches(m: dict, pts: list) -> bool:
    p = m.get("setka_point", m["point"])  # ступени с одной точкой сетки (T20v): `point` — номер в сетке из одной точки, `setka_point` — номер в файле сетки
    return (0 <= p < len(pts) and m["n_estimators"] in NS
            and all(same(pts[p][n], m["params"][n]) for n in GRID_PARAMS))


def analyze(cells: dict, horizons, grids: dict = GRIDS) -> dict:
    """Всё для таблицы: сетка, единица счёта, статистики параметров по h, проверка пар, счётчики угла по h и в целом."""
    by_h = {h: reps(cells, h) for h in horizons}
    params = {n: {h: stats([value(m, n) for m in by_h[h].values()], n) for h in horizons} for n in PARAMS}
    cc = {h: corner_counts(by_h[h]) for h in horizons}
    tot = {k: sum(cc[h][k] for h in horizons) for k in cc[next(iter(horizons))]}
    return {"grid": detect_grid(cells, grids), "common": is_common(cells), "pairs": pairs_inside(cells), "params": params,
            "corner_h": cc, "corner_all": tot}
