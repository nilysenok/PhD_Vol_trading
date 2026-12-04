"""L7: ряд ставки для оценки вариантов. Определения — в a_obshchee (одни на L6 и L7), здесь только имена оттуда.

По умолчанию: до 30.12.2025 — `rf_daily·365` из msp_positions.parquet (ряд печати), дальше — по датам вступления
в силу из csv проекта. `--stavka <файл>` (csv или parquet) заменяет ряд на ВСЁМ периоде расчёта; файл, который не
начинается не позже первой даты позиций, — отказ (ничего не заполняется задним числом).
Строки файла после 03.02.2026 не применяются: это справочник дат вступления (число таких строк возвращается).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l2_yadro as Y  # noqa: E402,F401  (тест берёт S.Y.load_rf_stored)
from a_obshchee import F_MSP_POS as MSP_POZICII  # noqa: E402,F401
from a_obshchee import F_STAVKA as STAVKA_HVOST  # noqa: E402,F401
from a_obshchee import hashi_stavki, stavka_rascheta as stavka  # noqa: E402,F401
