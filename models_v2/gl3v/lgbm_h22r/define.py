"""H22-90 / H22-91 (В22-REG): определения ступеней — записаны до счёта (REGISTR.md), после просмотра не меняются.

Ступени (членов два: F3 и MON; схема обучения — `lgbm_h22bag.train.fit_one` / `lgbm_irao.probe.fit_model` без изменений, кроме названных параметров):
  H22-90 — матрица действующих членов (234 столбца); оба члена с `feature_fraction_bynode = 0,5` и `extra_trees = True`; прочее — как у члена (colsample_bytree 0,98, листьев 182, число деревьев — из json).
  H22-91 — матрица H22-63 (только 23 собственных); F3 с `linear_tree = True`, `linear_lambda = LIN_LAMBDA`; **MON — без линейных листьев** (монотонность +1 по 7 столбцам несовместима с линейными листьями
           в LightGBM 4.6.0: параметры принимаются без ошибки, но коэффициенты листьев по ограниченным столбцам не ограничены и нарушают монотонность — проверка в тестах и `--mono-probe`); MON ступени = MON H22-63.
b = 0 — весь обучающий набор; b = 1…8 — без 2 % дат схемы H22-60 (зерно генератора 1000·b + s). Зёрна модели 42 / 43 / 44, шаги 2017…2021.
"""
from __future__ import annotations

STAGES = ("H22-90", "H22-91")
FIT_ORDER = ("H22-91", "H22-90")  # порядок обучения: быстрая ступень на 23 входах — первой, до таблицы
BS = tuple(range(0, 9))
MEMBERS = ("F3", "MON")
MATRIX = {"H22-90": "ID", "H22-91": "H22-63"}  # матрицы: действующая 234 столбца (`panel.build_matrix`) | `lgbm_h22s.matrix.build(root, "H22-63")`, 23 собственных
N_INPUTS = {"H22-90": 234, "H22-91": 23}
FFBN, LIN_LAMBDA = 0.5, 1e-6
EXTRA = {"H22-90": {"feature_fraction_bynode": FFBN, "extra_trees": True}, "H22-91": {"linear_tree": True, "linear_lambda": LIN_LAMBDA}}
NEW_PARAMS = {("H22-90", "F3"), ("H22-90", "MON"), ("H22-91", "F3")}  # (ступень, член), у которых новые параметры действуют; (H22-91, MON) — без них (монотонность)


def fit_args(stage: str, member: str, on: bool = True) -> tuple:
    """(mono, over): флаг монотонности MON из 7 (схема `probe.fit_model`) и параметры LightGBM поверх схемы члена. on = False — новые параметры выключены (известный ответ: действующий член)."""
    if stage not in EXTRA or member not in MEMBERS:
        raise ValueError(f"ступень {stage!r} или член {member!r} вне определения")
    return member == "MON", (dict(EXTRA[stage]) if on and (stage, member) in NEW_PARAMS else {})


def expect_flags(stage: str, member: str, on: bool = True) -> dict:
    """Что обязано быть в строке обученной модели (`train.model_flags`): ключ → значение."""
    plain = {"extra_trees": 0, "feature_fraction_bynode": 1.0, "linear_tree": 0}
    if not on or (stage, member) not in NEW_PARAMS:
        return plain
    return {"extra_trees": 1, "feature_fraction_bynode": FFBN, "linear_tree": 0} if stage == "H22-90" else {**plain, "linear_tree": 1, "linear_lambda": LIN_LAMBDA}


def linear_expected(stage: str, member: str, on: bool = True) -> bool:
    """Ожидаются ли линейные листья с коэффициентами."""
    return on and stage == "H22-91" and (stage, member) in NEW_PARAMS
