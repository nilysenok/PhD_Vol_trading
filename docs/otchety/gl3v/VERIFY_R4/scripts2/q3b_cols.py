"""Р4-V2 п.3: колонки и размеры файлов рядов из снимка TAB3."""
import json
import pandas as pd
R = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/"
s = json.load(open(R + "docs/otchety/gl3v/TAB/TAB3_SNAPSHOT.json"))
files = {}
for h, v in s["fix"].items():
    for x in v["versions"]:
        if x.get("recommended"):
            files[(x["model"], int(h))] = x["files"]
for k, v in s["m7"].items():
    m, h = k.split("|"); files[(m, int(h))] = v
for k in sorted(files):
    f = files[k]
    d = pd.read_parquet(R + f[0])
    print(k, len(f), f[0].split("/")[-1], list(d.columns), len(d), d["date"].min() if "date" in d else "", d["date"].max() if "date" in d else "")
