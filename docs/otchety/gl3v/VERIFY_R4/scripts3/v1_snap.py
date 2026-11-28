"""Показ снимка TAB3_SNAPSHOT.json: ключи верхнего уровня и версии по h."""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[2]
S = json.load(open(R / "TAB" / "TAB3_SNAPSHOT.json", encoding="utf-8"))
print("top:", list(S))
for k, v in S.items():
    if k == "fix":
        for h, d in v.items():
            print("== FIX h", h, {x: d[x] for x in d if x != "versions"})
            for r in d["versions"]:
                print("  ", r["model"], r["series_id"], r["role"][:30], r["roles"], r["kl"], "rec" if r["recommended"] else "",
                      r["m17_full_cal"], [f.split("/")[-1] for f in r["files"]])
    else:
        print("==", k, json.dumps(v, ensure_ascii=False)[:1500])
