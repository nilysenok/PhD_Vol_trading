"""Р8c-CAL: печать таблиц `MECH_CAL.csv` / `ROB_CAL.csv` / `INV_CAL.csv` (только чтение). Запуск: python3 -W ignore docs/otchety/gl3v/T4/CAL/diag/show.py [mech|rob|inv]"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1]
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 500)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 60)

what = sys.argv[1] if len(sys.argv) > 1 else "mech"
if what == "mech":
    d = pd.read_csv(OUT / "MECH_CAL.csv")
    cols = ["h", "mech", "n", "n_nopit", "n_pit_active", "share_m17_pct", "mean_lnu_ev", "mean_lnu_rest", "ratio", "orc_pct", "pit_pct", "pit_a_pct", "pit_nopit_pct", "p_dm", "mde50_pct", "mde80_pct"]
    print(d[cols].round(3).to_string(index=False))
elif what == "rob":
    print(pd.read_csv(OUT / "ROB_CAL.csv").round(3).to_string(index=False))
else:
    print(pd.read_csv(OUT / "INV_CAL.csv").to_string(index=False))
