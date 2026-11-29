"""Р5-VER7: версии FIX h5 (роли, id, КЛ) — только чтение манифеста."""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[4]
for h in (5,):
    m = json.load(open(R / f"docs/otchety/gl3v/FIX/FIX_h{h}.json", encoding="utf-8"))
    print([k for k in m if k != "versions"])
    for v in m["versions"]:
        print(v["model"], v["series_id"], v["kl"], v.get("role"), v.get("recommended"), round(v.get("m17_full_cal", 0), 4), len(v["series"]), list(v["series"])[0][-60:])
    print("hybrid:", json.dumps(m["hybrid"], ensure_ascii=False)[:1500])
    print("release/commit:", m["release"], m["commit"], m["v"])
