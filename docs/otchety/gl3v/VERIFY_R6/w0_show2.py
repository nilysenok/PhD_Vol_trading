"""Р5-VER6: файлы версий в снимке TAB3 против серий манифеста FIX (только чтение)."""
import json
from pathlib import Path

G = Path(__file__).resolve().parents[1]
s = json.load(open(G / "TAB/TAB3_SNAPSHOT.json", encoding="utf-8"))
for h in (1, 5, 22):
    j = json.load(open(G / f"FIX/FIX_h{h}.json", encoding="utf-8"))
    for v, sv in zip(j["versions"], s["fix"][str(h)]["versions"]):
        assert v["series_id"] == sv["series_id"] and v["kl"] == sv["kl"], (v["series_id"], sv["series_id"])
        print(h, v["series_id"], v["kl"])
        print("    FIX series:", [k.split("/")[-1] for k in v["series"]])
        print("    snap files:", [k.split("/")[-1] for k in sv["files"]])
print({k: s[k] for k in ("hyb_h1", "hyb_res", "v")})
print(list(s["inputs"])[:10] if isinstance(s["inputs"], dict) else s["inputs"][:3])
