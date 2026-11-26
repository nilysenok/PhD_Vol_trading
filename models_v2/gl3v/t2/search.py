"""X4b: переподбор HP внутри шага Y — куб LHS-40, последовательное отсечение 40 → 15 → 6 по блокам в хронологическом порядке.

Потеря точки на блоке — лучший rmse (ln) ранней остановки (patience 50, потолок 1000) на валидации блока; модель — seed 42 у всех
кубов (X4b-R отличается только seed куба). Финалисты оцениваются на всех K блоках, выбор — по средней по блокам потере.
Таблица hp_<id>_h<h>.json: шаг → {hp, loss_blocks, mean_loss, n_fits}. Диагностика (iii): доля параметров у границы куба (5 % шкалы).
"""
from __future__ import annotations

import json

import numpy as np

from models_v2.gl3v.t2 import core, steps
from models_v2.gl3v.t2.spec import RANGES, Spec, lhs_cube

KEEP = (15, 6)
SEARCH_SEED = 42


def point_loss(ctx, sp: Spec, hp: dict, b: int, memo: dict, key) -> float:
    """Потеря точки на блоке b (кэш в памяти по (индекс точки, блок))."""
    k = (key, b)
    if k not in memo:
        t, valid = ctx.target(sp.target)
        tr, va = ctx.block(b, valid)
        _, _, sc = steps.fit_es(ctx.X, t, tr, va, hp, SEARCH_SEED, steps.CAP)
        memo[k] = sc
    return memo[k]


def search_year(ctx, sp: Spec, Y: int, cube: list) -> dict:
    """Отсечение 40 → 15 → 6 по блокам; возвращает победителя и потери."""
    bl = ctx.blocks(Y)
    memo: dict = {}
    alive = list(range(len(cube)))
    for r, keep in enumerate((*KEEP, 1)):
        b = bl[min(r, len(bl) - 1)]
        used = bl[: min(r + 1, len(bl))]
        mean = {i: float(np.mean([point_loss(ctx, sp, cube[i], bb, memo, i) for bb in used])) for i in alive}
        alive = sorted(alive, key=lambda i: (mean[i], i))[:keep] if r < 2 else alive
        if r == 2:
            full = {i: float(np.mean([point_loss(ctx, sp, cube[i], bb, memo, i) for bb in bl])) for i in alive}
            best = min(alive, key=lambda i: (full[i], i))
    return {"i": best, "hp": cube[best], "mean_loss": full[best], "loss_blocks": [memo[(best, bb)] for bb in bl],
            "n_fits": len(memo), "h0_loss": None}


def h0_loss(ctx, sp: Spec, Y: int) -> float:
    """Средняя по блокам потеря HP-H0 (база критерия 4.3 (i))."""
    from models_v2.gl3v.t2.spec import H0
    memo: dict = {}
    return float(np.mean([point_loss(ctx, sp, dict(H0), b, memo, "H0") for b in ctx.blocks(Y)]))


def edge_share(hp: dict) -> float:
    """Доля параметров (из 7) в пределах 5 % шкалы (лог для лог-шкал) от границы куба."""
    n = 0
    for name, kind, lo, hi in RANGES:
        v = hp[name]
        u = (np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo)) if kind == "log" else (v - lo) / (hi - lo)
        n += int(u <= 0.05 or u >= 0.95)
    return n / len(RANGES)


def run(ctx, sp: Spec, ref: str, cube_seed: int) -> dict:
    """Поиск для всех шагов dev; запись hp_<ref>_h<h>.json (однократная: существующий файл не перезаписывается)."""
    p = steps.hp_table_path(ref, ctx.h)
    if p.exists():
        return json.loads(p.read_text())
    cube = lhs_cube(cube_seed)
    tab = {}
    for Y in core.YEARS:
        r = search_year(ctx, sp, Y, cube)
        r["h0_loss"] = h0_loss(ctx, sp, Y)
        r["edge_share"] = edge_share(r["hp"])
        tab[str(Y)] = r
    p.write_text(json.dumps(tab, indent=1, sort_keys=True))
    return tab
