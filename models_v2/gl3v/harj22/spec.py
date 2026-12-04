"""Проверка устойчивости HAR-J h22 `UPR8.HJ22.N1` (карточка `docs/plany/ustojchivost_HJ22/KARTOCHKA.md`, часть А; 0 обучений).

Здесь — единственное место вписанных чисел: объявленные до счёта границы карточки (цель, seed, B, окна, блоки). Ряд читается по манифесту
`FIX/FIX_h22.json` (путь и sha — из манифеста, не отсюда). Окно full — по дате прогноза, год ≤ 2025; данные 2026 не читаются.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "docs/otchety/gl3v/FIX/FIX_h22.json"
CARD = ROOT / "docs/plany/ustojchivost_HJ22/KARTOCHKA.md"
DECISIONS = ROOT / "docs/otchety/gl3v/UPR8/decisions_HJ22.json"
T2019_CSV = ROOT / "docs/otchety/gl3v/TAB/T2019/T2019.csv"
T2019_SPEC = ROOT / "docs/otchety/gl3v/TAB/T2019/T2019_SPEC.md"
T2019_DIR = ROOT / "data/regen/gl3v/T2019"  # ряды протокола «тест 2019»: `<id>_h<h>.parquet` (только чтение)
TAB32 = ROOT / "docs/otchety/gl3v/TAB/TAB_ITOG_3.2.csv"
OUT = ROOT / "docs/plany/harj/H22"
PREFIX = "H22_"

SERIES_ID = "UPR8.HJ22.N1"
H = 22
TAB32_ROW, TAB32_COL = "Среднее 2017-2025", f"QLIKE H = {H}"  # итог таблицы 3.2 проекта для h = 22
GOAL = 0.900  # цель М17 full (Ж-341; карточка §0): «цель теряется» — строго М17 > GOAL
GOAL_2019 = 0.456  # цель теста 2019 для h22 (блок 1 владельца, ZHURNAL.md)
YEARS = tuple(range(2017, 2026))
DEV_YEARS = tuple(range(2017, 2022))
TOL_REL = 1e-12  # допуск Ц0 (карточка §3, Ц0)

SEED = 2811  # карточка §3, М2: основной seed, B = 9999; seeds 2812, 2813 — только погрешность Монте-Карло доли
SEEDS = (2811, 2812, 2813)
B_MAIN = 9999
B_NI = 2000  # как в UPR8 (решение (42)), второй строкой
BLOCK_H = {22: 11, 44: 22, 88: 44}  # средний блок → h для `stat.boot.mean_block(h) = max(22, 2h)`; основной блок 44 (h = 22)
BLOCK_MAIN = 44
WINDOWS5 = ((2017, 2024), (2018, 2025), (2017, 2023), (2018, 2024), (2019, 2025))  # М5, объявлены до счёта (м16)
