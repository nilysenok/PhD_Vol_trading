"""Р5-VER6: обзор FIX R6 (роли по h) и структуры снимка. Только чтение."""
import json
from pathlib import Path

G = Path(__file__).resolve().parents[1]
for h in (1, 5, 22):
    j = json.load(open(G / f"FIX/FIX_h{h}.json", encoding="utf-8"))
    print("h", h, "ключи верхнего уровня:", [k for k in j if k != "versions"], "; ключи версии:", sorted(j["versions"][0]) if "versions" in j else "")
    for v in j["versions"]:
        print("  ", v["series_id"], v["model"], v["kl"], "role", v["role"], "rec", v["recommended"], v.get("roles") if "roles" in v else v.get("roles_of", ""),
              "n_in", v.get("n_inputs"), "m17f", round(v.get("m17_full_cal", float("nan")), 6) if v.get("m17_full_cal") is not None else None)
s = json.load(open(G / "TAB/TAB3_SNAPSHOT.json", encoding="utf-8"))
print("snapshot keys", list(s))
print("hyb_h1", s["hyb_h1"])
print({k: v for k, v in s["m7"].items()})
