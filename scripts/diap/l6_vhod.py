"""L6: входы подхода A — чтение позиций, цен и ставки с жёсткой границей 03.02.2026.

Читается только то, что уже есть: позиции walk-forward (П1, источник печати), позиции L4 (П2),
цены, ставка. Строки с датой позже LAST не читаются (фильтр при чтении) и в расчёт не попадают
(proverit_daty отказывает на любом входе с такой датой). Защита дат, ставка и sha256 — в a_obshchee (здесь — имена оттуда).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l2_yadro as Y  # noqa: E402
from a_obshchee import (F_MSP_POS, F_STAVKA, LAST, START, chitat, proverit_daty, sha256,  # noqa: E402,F401
                        stavka_diagnostika, stavka_iz_faila, stavka_umolchanie, stavka_vstuplenie)

ROOT = Y.ROOT
P1_END = pd.Timestamp("2025-12-30")  # последняя дата wf_positions_A (источник печати)
PERIODS = {"P1": (START, P1_END), "P2": (START, LAST)}
STRAT = {"S5": "S5_PivotPoints", "S6": "S6_VWAP"}
F_WF = Y.STR / "walkforward/wf_positions_A.parquet"
F_POZ = ROOT / "docs/plany/diap/vyhod/l4/pozicii_S5S6_daily.parquet"
F_OHLCV = Y.STR / "data/ohlcv_daily_full.parquet"  # data/ohlcv_daily_full.parquet в корне копии нет
F_PTK = Y.STR / "descriptive/per_ticker_stats.csv"
F_MSP = Y.STR / "msp/msp_results.csv"
F_PERSTRAT = Y.STR / "msp/perstrat_results.csv"
F_USTOJ = ROOT / "docs/plany/diap/tables/l2_ustojch_bumagi.csv"
F_FIG = ROOT / "moex_volatility/scripts/fig_4_1_4_2.py"
COLS = ["date", "ticker", "position", "daily_gross_return"]


def vybrat_period(d, period):
    a, b = PERIODS[period]
    return d[(d["date"] >= a) & (d["date"] <= b)].sort_values(["ticker", "date"]).reset_index(drop=True)


def pozicii_p1():
    """П1: wf_positions_A.parquet, S5 и S6 (источник напечатанного)."""
    w = chitat(F_WF)
    return {s: vybrat_period(w[w["strategy"] == s][COLS], "P1") for s in STRAT}


def pozicii_p2():
    """П2: pozicii_S5S6_daily.parquet, approach A, test_year 2022–2026 (SHA-256 09622b8d…)."""
    p = chitat(F_POZ, extra=[("approach", "==", "A")])
    p = p[p["test_year"] >= 2022]
    return {s: vybrat_period(p[p["strategy"] == v][COLS], "P2") for s, v in STRAT.items()}


def ceny():
    return chitat(F_OHLCV)
