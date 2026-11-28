"""Схемы рядов из снимка TAB3 (колонки, число строк, диапазон дат)."""
import json
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[5]
S = json.load(open(R / "docs/otchety/gl3v/TAB/TAB3_SNAPSHOT.json", encoding="utf-8"))
seen = set()
fl = []
for h, d in S["fix"].items():
    for v in d["versions"]:
        fl += [(f"{v['model']}|{v['series_id']}|{v['kl']}|h{h}", p) for p in v["files"][:1]]
for k, v in S["m7"].items():
    fl.append((k, v[0]))
fl.append(("hyb_h1", S["hyb_h1"]["files"][0]))
for name, p in fl:
    d = pd.read_parquet(R / p)
    print(name, p.split("/")[-1], len(d), list(d.columns)[:12], str(d["date"].min())[:10], str(d["date"].max())[:10])
