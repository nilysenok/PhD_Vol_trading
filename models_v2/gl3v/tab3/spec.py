"""Р4-TAB3: константы (пути, имена, цели из блока Ж-314 п. 11.6) — единственное место, где допустимы вписанные числа."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DOCS = ROOT / "docs/otchety/gl3v"
TAB = DOCS / "TAB"
DATA = ROOT / "data/regen/gl3v"
OUT_PREFIX = "TAB_ITOG_"
SNAPSHOT = TAB / "TAB3_SNAPSHOT.json"
LAST = 2025  # последний год даты прогноза; данных с 02.03.2026 не читать (толкование (60))
HS = (1, 5, 22)
YEARS = tuple(range(2017, LAST + 1))
SCALE = 10_000  # ×10⁴, MET_SPEC.md п. 2
MODELS = ("HAR-J", "XGBoost", "LightGBM", "Гибрид", "GJR-GARCH", "LSTM", "GRU")
M7_FILES = {"GJR-GARCH": "M7/M7-GJRZ-full_h{h}.parquet", "LSTM": "M7/M7-LSTM-full_h{h}.parquet", "GRU": "M7/M7-GRU-full_h{h}.parquet"}
FIX_MODELS = {"HAR-J": "HAR-J", "XGBoost": "XGBoost", "LightGBM": "LightGBM"}
HYB_H1_MD = DOCS / "T4/C4/H1_FIX_KEYS.md"
C4_FULL_MD = DOCS / "T4/C4/C4_FULL.md"  # итог цикла 4: какой резерв у гибрида на h5, h22 (толкование (47), (67)) и его М17 full
# цели таблицы 3.6 (блок Ж-314 п. 11.6; М17 full) — столбец «цель»; гибрид в достижения не входит при резерве (47)
TARGETS = {("HAR-J", 1): 0.480, ("HAR-J", 5): 0.740, ("HAR-J", 22): 0.900, ("XGBoost", 1): 0.390, ("XGBoost", 5): 0.930, ("XGBoost", 22): 1.100,
           ("LightGBM", 1): 0.370, ("LightGBM", 5): 0.800, ("LightGBM", 22): 0.850, ("Гибрид", 1): 0.300, ("Гибрид", 5): 0.600, ("Гибрид", 22): 0.700}
# входы-таблицы (sha в снимке; изменение входа после --write — красный --check с именем файла)
INPUT_TABLES = {"ishodnye": DOCS / "DISS/ISHODNYE.csv", "t2019": TAB / "T2019/T2019.csv", "cells": TAB / "TAB_CELLS.csv",
                "zh1": DOCS / "STAT/FINAL_ZH1.csv", "zh2": DOCS / "STAT/FINAL_ZH2.csv", "dm_old": DOCS / "audit/A1_dm_recompute.csv",
                "rmse_a1": DOCS / "audit/A1_rmse_mae_recompute.csv", "nifix": DOCS / "STAT/NI_FIX.csv"}
# соответствие нумерации блока Ж-314 (3.1–3.8) и docx правки_5; 3.9 — таблица docx 3.3 («девятая», A1), см. TAB_ITOG_3.9.md
DOCX_NO = {"3.1": "3.1", "3.2": "3.2", "3.3": "3.4", "3.4": "3.5", "3.5": "3.6", "3.6": "3.7", "3.7": "3.8", "3.8": "3.9", "3.9": "3.3"}
TEST2019_NOTE = ("Тест 2019 по историческому протоколу (обучение ≤ 2018, оценка 2019) — не вне выборки отбора: модели выбирались на dev 2017–2021, "
                 "который включает 2019 (толкование (58)). Не смешивать с М17 full 2017–2025 (в другой шапке).")
HYB_2019_NOTE = ("Гибрид на тесте 2019: h1 — ступень D1 (C2) над B0 = L, обучение t⁺ ≤ 2018-12-31, подбора на 2019 нет; но D1 выбрана на dev 2018–2021, "
                 "который включает 2019 (толкование (58)), поэтому число не вне выборки отбора. h5, h22 — резерв (47), (63): побитная копия ряда резерва, расчёта нет "
                 "(гибрид h5 с выпуска FIX R7 — C7 ANC (109), на тесте 2019 он не считался: строка h5 — резерв HAR-C, справочно); в «первое место» и достижение целей не входит.")
FULL_NOTE ="М17 full: даты прогноза 2017–2025, равновзвешенное среднее по 17 бумагам; t⁺ в январе–феврале 2026 входит в определение (60)."
