"""Факты блока «Состав модели» из меты ячеек и реестров ступеней: числа моделей и деревьев, входы, опора, зёрна, окно, «как получено»."""
from __future__ import annotations

import statistics

from .consts import EPS, FIXED, NS
from . import tabl_otbor
from .tabl_baza import base_notes, regressors, tree_inputs
from .tabl_cells import all_meta

LEAF_KEYS = ("leaves", "n_leaves", "trees", "n_trees", "best_iteration")  # если появятся в мете — таблицу надо дополнить, а не писать «не сохранено»
SLIDING = ("T4", "T6_4")  # скользящее окно деревьев: ширина в мете ячеек не сохранена — генератор такие ступени не описывает


def how(gp: dict, cells: dict) -> str:
    """Как получено значение: сетка, общий/свой выбор, годы валидации — по мете ячеек."""
    m = next(all_meta(cells))
    years = "по всем прошлым валидационным годам (якоря до прогнозного)" if "anchors" in m else "по валидационному году Y−1"
    who = "общий для бумаг" if gp["common"] else "свой для каждой бумаги"
    g = gp["grid"]
    if g is None:
        return f"значения не из файлов сеток (SETKA.csv, SETKA_T5.csv): {who}"
    return f"выбор на валидации по QLIKE: сетка из {g['k']} точек × {len(NS)} значений числа деревьев, {who}, {years}"


def facts(stage: str, cells: dict, horizons, years) -> dict:
    if stage.startswith(SLIDING):
        raise NotImplementedError(f"{stage}: скользящее окно деревьев в мете не сохранено, генератор его не описывает")
    metas = list(all_meta(cells))
    saved = sorted({k for m in metas for k in LEAF_KEYS if k in m})
    if saved:
        raise NotImplementedError(f"в мете ячеек есть {saved}: добавить число деревьев и листьев из бустеров в таблицу")
    nf = sorted({m["n_features"] for m in metas})
    otbor = tabl_otbor.collect(stage, cells, horizons, years) if tabl_otbor.applies(stage) else None
    if otbor is not None:
        names, text = None, otbor["text"]
    else:
        names, text = tree_inputs(stage, nf[0]) if len(nf) == 1 else (None, f"{nf[0]}–{nf[-1]} входов (по якорям разное)")
    by_h = {h: [m for (hh, _), row in cells.items() if hh == h for m in row.values()] for h in horizons}
    seeds = metas[0].get("seeds") or [FIXED["seed"]]
    return {"n_models": {h: len(v) for h, v in by_h.items()}, "trees": {h: statistics.fmean(m["n_estimators"] for m in v) for h, v in by_h.items()},
            "inputs": (names, text), "regs": regressors(stage, metas[0]), "notes": base_notes(metas[0]), "seeds": seeds, "otbor": otbor,
            "years": (years[0], years[-1]), "target": f"ln(RV_{{t+h}} + {EPS:.0e})"}
