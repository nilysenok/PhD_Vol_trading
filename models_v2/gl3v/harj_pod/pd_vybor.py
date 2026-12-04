"""HARJ-POD: правило выбора, записанное до счёта (`docs/plany/harj/ZHURNAL.md`, «Правило выбора», п. 3 и 5). Клетка — словарь {id, full: {h}, test: {h}, dev: {h}, D, R, order}.
Лучше меньшая D; если D отличаются меньше чем на 0,1 п.п. от наименьшей (группа равенства) — меньшая R, затем меньшая D, затем порядок. Выбор по full-отклонению отдельно не делается: только D (шесть чисел).
Вторая картина: для каждого h клетка с наименьшей D_h; показывается, если её наибольшая D_h меньше D основной больше чем на 0,5 п.п."""
from __future__ import annotations

from . import pd_metr as M, pd_spec as S


def make(cid: str, full: dict, test: dict, dev: dict, order: int = 0, krug=None) -> dict:
    return {"id": cid, "full": full, "test": test, "dev": dev, "D": M.dist(full, test), "R": M.r_value(dev), "order": order, "krug": krug}


def key(c: dict) -> tuple:
    return (c["R"], c["D"], c["order"])


def group(cells: list) -> list:
    """Группа равенства: клетки, у которых D меньше наименьшей D больше чем на 0,1 п.п. не выше (разность строго меньше 0,1)."""
    dmin = min(c["D"] for c in cells)
    return [c for c in cells if c["D"] - dmin < S.EQ_PP - 1e-12]


def best(cells: list) -> dict:
    g = group(cells)
    return min(g, key=key) if len(g) > 1 else g[0]


def pool(circle: list, prior: dict | None) -> list:
    """Клетки круга и лучшая клетка прежних кругов (если её id в круге — это та же клетка, один экземпляр, числа круга)."""
    ids = {c["id"] for c in circle}
    extra = [dict(prior, order=len(circle), krug=prior.get("krug"))] if prior and prior["id"] not in ids else []
    return circle + extra


def second_picture(cells: list, main: dict) -> dict:
    """{'by_h': {h: клетка с наименьшей D_h}, 'D2': наибольшая D_h этих клеток, 'show': D основной − D2 > 0,5 п.п.}."""
    by_h = {h: min(cells, key=lambda c: (M.dist_h(c["full"], c["test"], h), c["R"], c["order"])) for h in S.HORIZONS}
    d2 = max(M.dist_h(c["full"], c["test"], h) for h, c in by_h.items())
    return {"by_h": by_h, "D2": d2, "show": main["D"] - d2 > S.SECOND_PP + 1e-12}


def select(circle: list, prior: dict | None = None) -> dict:
    """Основной выбор среди клеток круга И лучшей прежней; улучшение круга — наименьшая D круга меньше D прежней лучшей больше чем на 0,1 п.п."""
    cells = pool(circle, prior)
    main = best(cells)
    dmin_circle = min(c["D"] for c in circle)
    gain = (prior["D"] - dmin_circle) if prior else None
    return {"main": main, "group": group(cells), "second": second_picture(cells, main), "cells": cells, "gain": gain,
            "improved": bool(gain is not None and gain > S.EQ_PP + 1e-12) if prior else None, "dmin_circle": dmin_circle}
