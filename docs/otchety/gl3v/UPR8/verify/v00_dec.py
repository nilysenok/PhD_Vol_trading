"""VUPR: читает decisions_*.json автора (без импорта upr8) и печатает ступени принятых кандидатов (структура, КЛ, числа авторa)."""
import json
from pathlib import Path

D = Path(__file__).resolve().parents[1]
WIN = {"HJ22": "N1", "XG1": "I120", "XG5": "I5", "XG22": "L6", "LG5": "GF175"}
for cell, k in WIN.items():
    j = json.loads((D / f"decisions_{cell}.json").read_text())
    s = next(x for x in j["steps"] if x["id"].endswith("." + k))
    print("=====", cell, "winner:", j["winner"], "kl:", s["kl"])
    print(" cfg", s["cfg"])
    print(" cx", s["cx"], "base_cx", j["base_cx"])
    print(" cuts", s["cuts_pct"])
    print(" m17_dev", s["m17_dev"])
    for nm in ("vs_base", "vs_exact"):
        v = s[nm]
        if v is None:
            print(" ", nm, None)
            continue
        print(" ", nm, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items() if a not in ("stab",)})
        if "stab" in v:
            st = v["stab"]
            print("    tickers_ok", st["tickers_ok"], "years_ok", st["years_ok"], "years", {a: round(b, 3) for a, b in st["years"].items()})
    print(" verdict", s["verdict"])
    print(" step keys", sorted(s.keys()), "steps-inner", s["steps"] if not isinstance(s["steps"], list) else s["steps"][:1])
