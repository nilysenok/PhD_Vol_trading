"""Показ итоговых CSV: python3 v0_show.py <имя файла в TAB/ или FIG/>"""
import csv
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
name = sys.argv[1]
p = R / ("FIG" if name.startswith("FIG") else "TAB") / name
rows = list(csv.reader(open(p, encoding="utf-8")))
print(rows[0])
for r in rows[1:]:
    print(" | ".join(x[:70] for x in r))
