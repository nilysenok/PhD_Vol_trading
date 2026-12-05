"""H22-71 / H22-72 (В20-IC): определения ступеней, групп признаков и ограничений LightGBM — записаны до счёта (REGISTR.md), после просмотра не меняются.

Ступени (членов два: F3 и MON, схема обучения — `lgbm_h22bag.train.fit_one` без изменений, кроме названных параметров):
  H22-71 — оба члена с `interaction_constraints = [собственные 23 | внешние 211]` (индексы столбцов матрицы 234 в порядке config.json: 0…22 | 23…233); MON сохраняет свои 7 монотонных +1.
  H22-72 — F3 без изменений (повторное обучение: b = 1…8 обязаны совпасть побитно с рядами H22-60); MON14 = монотонность +1 по 14 собственным (7 MON + 7 новых), ограничений взаимодействий нет.
Контроли (вне 540, вне вердикта; b = 1 — те же строки, что у реализации b = 1 ряда H22-60):
  H22-71K — F3 с теми же группами, внешний блок матрицы — значения даты на 252 сессии раньше (циклический сдвиг по различным датам пар, SHIFT);
  H22-72K — MON с монотонностью +1 по 7 столбцам MON и ещё 7 внешним стационарным столбцам RAND7 (выбраны `default_rng(0).choice` из 140 стационарных по `lgbm_h22s.define.classify`, перечень записан литералом).
"""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.common import data
from models_v2.gl3v.t3c7 import fit as f7

STAGES, CONTROLS = ("H22-71", "H22-72"), ("H22-71K", "H22-72K")
BS = tuple(range(0, 9))  # b = 0 — полный набор строк; b = 1…8 — возмущения схемы H22-60
MEMBERS = {"H22-71": ("F3", "MON"), "H22-72": ("F3", "MON"), "H22-71K": ("F3",), "H22-72K": ("MON",)}
BS_OF = {**{s: BS for s in STAGES}, **{c: (1,) for c in CONTROLS}}
MON14_EXTRA = ("rsv_pos", "rsv_neg", "rv_morning", "rv_midday", "rv_evening", "bv", "bv_annualized")
MON14 = tuple(f7.MONO) + MON14_EXTRA
RAND7 = ("idx_MOEXMM_rv_annualized_ma5", "idx_IMOEX_rv_annualized_ret1", "idx_CNYRUB_TOM_rv_annualized_ret22", "idx_RVI_rv_annualized_lag1", "idx_MOEXCN_rv_annualized_ret22",
         "idx_MOEXOG_rv_annualized_ret22", "yahoo_wti_ret5")
EVENING = ("rv", "rv_annualized", "rsv_pos", "rsv_neg", "bv", "bv_annualized")  # из 14 — значение дня d включает вечернюю сессию (аудит PRIZN, «заглядывает»)
SHIFT = 252
CTRL_OF = {"H22-71K": "H22-71", "H22-72K": "H22-72"}


def groups(cols: list) -> list:
    """[индексы 23 собственных, индексы 211 внешних] в матрице cols; группы покрывают все столбцы без пересечений (иначе ValueError)."""
    own = [i for i, c in enumerate(cols) if c in data.OWN_FEATURES]
    ext = [i for i, c in enumerate(cols) if c not in data.OWN_FEATURES]
    g = [own, ext]
    check_groups(g, len(cols))
    return g


def check_groups(g: list, n: int) -> None:
    flat = [i for part in g for i in part]
    if sorted(flat) != list(range(n)):
        raise ValueError("группы не покрывают столбцы матрицы без пересечений")


def mono_vector(names: tuple, cols: list) -> list:
    """Вектор monotone_constraints LightGBM: +1 у столбцов из names, иначе 0; отсутствующее имя — ValueError."""
    miss = [c for c in names if c not in cols]
    if miss:
        raise ValueError(f"нет столбцов для монотонности: {miss}")
    return [1 if c in names else 0 for c in cols]


def fit_args(stage: str, member: str, cols: list) -> tuple:
    """(mono, over): флаг монотонности MON из 7 (схема `probe.fit_model`) и параметры LightGBM поверх схемы члена."""
    if stage in ("H22-71", "H22-71K"):
        return member == "MON", {"interaction_constraints": groups(cols)}
    if stage == "H22-72":
        return False, ({"monotone_constraints": mono_vector(MON14, cols)} if member == "MON" else {})
    if stage == "H22-72K":
        return False, {"monotone_constraints": mono_vector(tuple(f7.MONO) + RAND7, cols)}
    raise ValueError(f"ступень {stage!r} вне определения")


def shifted(stage: str) -> bool:
    """Контроль «чужой год»: внешний блок матрицы сдвинут на SHIFT сессий."""
    return stage == "H22-71K"


def shift_external(X: np.ndarray, dates: np.ndarray, cols: list, k: int = SHIFT) -> np.ndarray:
    """Копия X, у которой внешние столбцы строки даты d — значения даты на k различных дат пар раньше (циклически); собственные не меняются."""
    ext = [i for i, c in enumerate(cols) if c not in data.OWN_FEATURES]
    _, first, inv = np.unique(dates, return_index=True, return_inverse=True)  # порядок результата numpy: уникальные, индексы первых, обратные
    E = np.roll(X[first][:, ext], k, axis=0)
    Y = X.copy()
    Y[:, ext] = E[inv]
    return Y
