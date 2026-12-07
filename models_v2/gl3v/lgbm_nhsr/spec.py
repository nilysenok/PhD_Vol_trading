"""Определения листа В33-SRAV: пути, окна, записанные числа ворот (чтение А). Обучений нет."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..lgbm_srav.spec import SravError  # noqa: F401  (одно исключение сравнения)

REPO = Path(__file__).resolve().parents[3]
NH = REPO / "data/regen/gl3v_lgbm/nh"
RYADY = NH / "ryady"  # сюда лист В33-RYADY кладёт ряд h1 теста 2019
DOC = REPO / "docs/plany/lgbm/nh/srav"
DATA = REPO / "data/regen/gl3v_lgbm/nh/srav"
LIMIT = pd.Timestamp("2026-02-03")  # любая читаемая строка не позже
B_END = pd.Timestamp("2025-12-31")  # чтение Б: дата цели не позже
YEARS = tuple(range(2017, 2026))
WINDOWS = {"full": YEARS, "без 2022": tuple(y for y in YEARS if y != 2022)}
TOL_KNOWN = 5.0e-7  # записанные числа даны с шестью знаками
TOL_TP = 0  # расхождений даты цели с HAR-J допустимо; только считаются и показываются

# горизонт-вариант → (h, подпись); порядок строк таблиц
VARIANTS = [("h1", 1, "h1"), ("h5", 5, "h5"), ("h22", 22, "h22 б/с"), ("h22k", 22, "h22 с/с")]
# записанные М17 (чтение А): новые версии full, прежние full, HAR-J full и тест 2019, новые тест 2019
KNOWN_NEW = {"h1": 0.359757, "h5": 0.625507, "h22": 0.848841, "h22k": 0.823033}
KNOWN_OLD = {"h1": 0.360250, "h5": 0.620229, "h22": 0.863762, "h22k": 0.839556}
OLD_ID = {"h1": "H1-5.OBA", "h5": "H5-7.SREZ", "h22": "H22-11.ENS.K", "h22k": "H22-18.ENSK1.K"}
KNOWN_HARJ = {1: 0.482459, 5: 0.729579, 22: 0.901400}
KNOWN_HARJ_T19 = {1: 0.298536, 5: 0.407206, 22: 0.462513}
KNOWN_T19 = {"h1PO": 0.267570, "h1P": 0.266391, "h5": 0.371057, "h22": 0.415257, "h22k": 0.396870}
NEW_ID = {"h1": "H1-N.OBA.P", "h5": "H5-NHS.DS", "h22": "H22-NHS.DS", "h22k": "H22-NHS.DS+K1"}
T19_ID = {"h1PO": "H1-N.OBA.PO", "h1P": "H1-N.OBA.P", "h5": "N+O", "h22": "P", "h22k": "P+K1"}
