"""Число различных тикеров в каждом ряду из FIX_h*.json (только столбец тикера)."""
import json
import collections
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path(".").resolve()
paths = set()
for h in (1, 5, 22):
    d = json.loads((ROOT / ("docs/otchety/gl3v/FIX/FIX_h%d.json" % h)).read_text(encoding="utf-8"))

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "series" and isinstance(v, dict):
                    paths.update(v.keys())
                else:
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(d)
dist = collections.Counter()
bad = []
nocol = []
for p in sorted(paths):
    f = ROOT / p
    if not f.exists():
        bad.append(p)
        continue
    names = pq.ParquetFile(f).schema_arrow.names
    col = next((c for c in ("ticker", "secid", "tic") if c in names), None)
    if col is None:
        nocol.append(p)
        continue
    n = len(set(pq.read_table(f, columns=[col]).column(col).to_pylist()))
    dist[n] += 1
    if n != 17:
        bad.append("%s n=%d" % (p, n))
print("рядов в FIX:", len(paths), "| распределение числа тикеров:", dict(dist))
print("без столбца тикера:", len(nocol), nocol[:5])
print("файла нет или число тикеров != 17:", bad[:10])
