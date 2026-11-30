"""VERIFY_B6 (Р7-VB6b): мои решения (42) по всем ступеням (`dec2_b6b.csv`) против записанных авторами `decisions.json` (T2S3, T2S4) и `S3_DECISIONS.json` (T3S3): принята, КЛ, потеря, верхняя граница (replica B = 2000, seed 2811).
Файлы авторов только читаются. Запуск после `b6b_dec2.py`: python3 -W ignore b6b_auth.py → auth_vs_mine_b6b.csv"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).parent
D = pd.read_csv(OUT / "dec2_b6b.csv")
rows = []
for pre, p in (("T2S3", "T2/S3/decisions.json"), ("T2S4", "T2/S4/decisions.json"), ("T3S3", "T3/S3/S3_DECISIONS.json")):
    d = json.loads((ROOT / "docs/otchety/gl3v" / p).read_text())
    for x in d.get("decisions", d) if isinstance(d.get("decisions", d), list) else d["decisions"]:
        lab = f"{pre}.{x['id']}"
        m = D[D["ступень"] == lab]
        if m.empty:
            rows.append({"ступень": lab, "в_моей_таблице": False})
            continue
        m = m.iloc[0]
        ni = x["ni"]
        rows.append({"ступень": lab, "в_моей_таблице": True, "принята_авт": bool(x["accepted"]), "принята_моя": bool(m["принята"]) if x["id"] != "ABL" else None, "КЛ_авт": x["pick"], "КЛ_моя": m["КЛ_кандидат"],
                     "потеря_авт": ni["loss_pct"], "потеря_моя": m["потеря_%"], "верх_авт": ni["upper90_pct"], "верх_моя_replica": m["верх_replica_%"],
                     "равны": bool(abs(ni["loss_pct"] - m["потеря_%"]) < 1e-3 and abs(ni["upper90_pct"] - m["верх_replica_%"]) < 5e-3 and x["pick"] == m["КЛ_кандидат"] and (x["id"] == "ABL" or bool(x["accepted"]) == bool(m["принята"])))})
df = pd.DataFrame(rows)
df.to_csv(OUT / "auth_vs_mine_b6b.csv", index=False)
print(df.round(4).to_string(index=False))
print("совпали:", int(df["равны"].fillna(False).sum()), "из", len(df))
