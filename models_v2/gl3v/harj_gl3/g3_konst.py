"""HARJ-GLAVA3: константы, пути, числа оригинала диссертации и контрольные числа версии K11.Jl15. Пакет только читает ряды `harj_itog2` и движок `harj_pod` (импорт), чужих файлов не правит.
Нумерация таблиц — блочная (`docs/otchety/gl3v/TAB/TAB_ITOG_3.*`): 3.1 HAR-J и GJR (тест 2019), 3.2 по годам, 3.3 бустинги и HAR-J (тест 2019), 3.5 семь моделей (тест 2019), 3.6 скользящая валидация (М17 full), 3.8 QLIKE, RMSE, MAE."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.harj_itog import it_spec as IS
from models_v2.gl3v.harj_itog2 import i2_spec as S2

ROOT = S2.ROOT
DOCS = ROOT / "docs/plany/harj/GLAVA3"
OUT = ROOT / "data/regen/gl3v/HARJ/GLAVA3"
SEL_ID = S2.SEL_ID
HORIZONS = (1, 5, 22)
YEARS = tuple(range(2017, 2026))
YEAR_2026 = 2026
LIMIT = pd.Timestamp("2026-02-03")  # последняя разрешённая дата; с 02.03.2026 — отложенная выборка, любая дата позже LIMIT — отказ
LAST_2025 = pd.Timestamp("2025-12-31")
ANCHOR_2026 = "2026-01-01"
TRAIN_MAX_DATE_2026 = pd.Timestamp("2024-12-31")  # обучение якоря 2026: дата пары не позже
TRAIN_MAX_TP_2026 = pd.Timestamp("2025-12-31")  # цель обучающей пары закрыта до 01.01.2026
CODE_FILES = ("g3_konst", "g3_ohrana", "g3_metriki", "g3_god2026", "g3_obshie", "g3_vklad", "g3_tablicy", "g3_vyhod", "g3_tekst", "g3_vidy", "g3_versiya", "g3_baza", "g3_kontrol", "g3_komanda")

RYADY = S2.RYADY
T2019_DIR = S2.OUT
GODA_ITOG2 = S2.DOCS / "GODA.csv"
TAB3 = ROOT / "docs/otchety/gl3v/TAB"
PANEL_NAME = "moex_volatility/data/features/features_all.parquet"

YEAR_GOAL = IS.YEAR_GOAL  # цели таблицы 3.2 по годам 2017–2025
FULL_GOAL, TEST_GOAL = S2.FULL_GOAL, S2.TEST_GOAL
# контрольные числа задания (К11.Jl15): М17 full и тест 2019 отдельным прогоном
CONTROL_FULL = {1: 0.488425, 5: 0.725221, 22: 0.882000}
CONTROL_TEST = {1: 0.300500, 5: 0.406838, 22: 0.464379}
# числа оригинала диссертации (docs/zadaniya/2026-11-28_gl3_zavershenie_blok.md:844-870, 892-894, 950-952, 1000-1007)
ORIG_2026 = {1: 0.568, 5: 0.494, 22: 0.650}  # таблица 3.2, строка «2026, неполный год»
# таблица 3.2 оригинала по годам (docs/zadaniya/2026-11-28_gl3_zavershenie_blok.md:11.2, строки 858-870; совпадает с DISS/ISHODNYE.csv:289-): {h: (2017, …, 2025)}
ORIG_YEAR = {1: (0.275, 0.418, 0.305, 0.464, 0.296, 1.307, 0.478, 0.438, 0.737), 5: (0.295, 0.482, 0.424, 0.572, 0.329, 3.264, 0.513, 0.547, 0.737),
             22: (0.318, 0.459, 0.467, 1.152, 0.492, 3.890, 0.502, 0.643, 0.725)}
ORIG_T2019 = {1: 0.305, 5: 0.424, 22: 0.467}  # таблицы 3.1, 3.3, 3.5: HAR-J, тест 2019
ORIG_FULL = {1: 0.524, 5: 0.796, 22: 0.961}  # таблицы 3.6 («было») и 3.8: QLIKE HAR-J, среднее девяти годовых
ORIG_RMSE = {1: 57.02, 5: 57.70, 22: 57.79}  # таблица 3.8: RMSE × 10⁴, HAR-J
ORIG_MAE = {1: 3.99, 5: 4.31, 22: 4.55}  # таблица 3.8: MAE × 10⁴, HAR-J
STATUS = "# статус: разработка, после аудита; отложенная выборка (даты с 02.03.2026) не открывалась; данные до 03.02.2026"
