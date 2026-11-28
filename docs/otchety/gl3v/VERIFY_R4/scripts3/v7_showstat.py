"""Показ строк окна full из STAT/FINAL_ZH1/2.csv."""
import sys
from pathlib import Path

import pandas as pd

S = Path(__file__).resolve().parents[2] / "STAT"
pd.set_option("display.width", 300, "display.max_columns", 40, "display.max_colwidth", 60)
for f in sys.argv[1:]:
    d = pd.read_csv(S / f)
    print(f, len(d), list(d.columns))
    d = d[d.window == "full"]
    print(d[["h", "hyp", "hybrid", "base", "T", "lag", "n_rows", "m17_new", "m17_base", "delta_pct", "dm_hln", "p1", "p_holm", "p_boot", "status"]].to_string())
