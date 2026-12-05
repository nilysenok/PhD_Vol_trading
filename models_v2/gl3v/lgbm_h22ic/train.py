"""Одно обучение В20-IC: (ступень, член, шаг, зерно, b). Схема — `lgbm_h22bag.train.fit_one` (P-деление, n деревьев из json, gbdt, без остановки, `n_jobs = 1`; b = 0 — весь набор строк, b = 1…8 — без 2 % дат)
плюс параметры ограничений ступени (`define.fit_args`). Разбор дампа обученной модели (`mixed_trees`) — в мете каждой модели: сколько деревьев смешивают группы «собственные | внешние»."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22bag import define as DB
from models_v2.gl3v.lgbm_h22ic import define as D
from models_v2.gl3v.lgbm_irao import probe as P


def tree_features(node: dict) -> set:
    """Признаки разбиений дерева из дампа LightGBM (`dump_model()['tree_info'][i]['tree_structure']`); обход без рекурсии."""
    out, stack = set(), [node]
    while stack:
        n = stack.pop()
        if "split_feature" in n:
            out.add(int(n["split_feature"]))
            stack += [n["left_child"], n["right_child"]]
    return out


def mixed_trees(booster, groups: list) -> dict:
    """Разбор дампа: сколько деревьев используют признаки более чем одной группы (`groups` — списки индексов столбцов). {trees, mixed, per_group, empty}."""
    grp = {i: k for k, part in enumerate(groups) for i in part}
    trees = booster.dump_model()["tree_info"]
    per, mixed, empty = [0] * len(groups), 0, 0
    for t in trees:
        f = {grp[i] for i in tree_features(t["tree_structure"])}
        if not f:
            empty += 1
        elif len(f) > 1:
            mixed += 1
        else:
            per[next(iter(f))] += 1
    return {"trees": len(trees), "mixed": mixed, "per_group": per, "empty": empty}


def fit_one(stage: str, member: str, pr: pd.DataFrame, X: np.ndarray, y: np.ndarray, cols: list, Y: int, seed: int, b: int, cut: pd.Timestamp | None = DB.CUT_DEV) -> dict:
    """{raw: ln-прогноз теста шага, meta}. Проверка PIT — до обучения; X уже подготовлена ступенью (у контроля — со сдвинутым внешним блоком)."""
    if stage not in D.MEMBERS or member not in D.MEMBERS[stage] or b not in D.BS_OF[stage]:
        raise ValueError(f"ступень {stage!r}, член {member!r} или b {b} вне определения")
    fit, _, test = P.split(pr, Y)
    drop = DB.drop_rows(pr["date"].to_numpy("datetime64[ns]"), fit, b, seed) if b > 0 else None
    use = fit if drop is None else fit[~np.isin(fit, drop)]
    DB.check_use(pr, use, test, Y, cut)
    mono, over = D.fit_args(stage, member, cols)
    r = P.fit_model(pr, X, y, cols, Y, seed, drop=drop, mono=mono, **over)
    if not np.array_equal(r["use"], use) or not np.array_equal(r["test"], test):
        raise ValueError("набор обучения / теста обучения не совпал с проверенным")
    dump = mixed_trees(r["m"].booster_, D.groups(cols))
    meta = {"member": member, "year": Y, "seed": seed, "b": b, "n_fit_split": int(len(fit)), "n_use": int(len(use)), "n_drop": 0 if drop is None else int(len(drop)),
            "frac_drop": 0.0 if drop is None else round(len(drop) / len(fit), 6), "n_trees": r["n_trees"], "wall_s": r["wall_s"], "max_tp_fit": str(pr["tp"].iloc[use].max().date()),
            "max_date_test": str(pr["date"].iloc[test].max().date()), "n_test": int(len(test)), "trees_mixed": dump["mixed"], "trees_own": dump["per_group"][0], "trees_ext": dump["per_group"][1],
            "trees_empty": dump["empty"], "n_inputs": len(cols)}
    return {"raw": r["raw"], "meta": meta}
