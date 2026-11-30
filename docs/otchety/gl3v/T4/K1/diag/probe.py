"""Р8-K1, разведка схем: столбцы рядов гибрида и версий FIX (только имена и границы дат; QLIKE не считается)."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT))

for h in (1, 5, 22):
    m = json.loads((ROOT / f"docs/otchety/gl3v/FIX/FIX_h{h}.json").read_text())
    f = ROOT / m["hybrid"]["frame"]["file"]
    d = pd.read_parquet(f)
    print(h, f.name, list(d.columns)[:30], d["date"].min(), d["date"].max(), len(d))
    for v in m["versions"]:
        if v["role"] == "exact":
            print("  ", v["model"], v["series_id"], v["kl"], v.get("files_by_window", {}).get("dev") if v.get("files_by_window") else v.get("series"))
