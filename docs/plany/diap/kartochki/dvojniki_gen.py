"""Двойники допущенных вариантов с размером позиции по правилу карточки C7, п. 1.5 (механически, без выбора).

Запуск: python3 docs/plany/diap/kartochki/dvojniki_gen.py C7 C7r 7
Читает `cel/reestr.csv` (строки карточки-источника с `dopushchen = 1` и размером 1), пишет `<новая>_varianty.json`.
s: r = доходность R, d = |просадка R| при размере 1; a = T_r/r, b = T_d/d;
a <= b -> s = sqrt(a*b); иначе s = 2/(r/T_r + d/T_d); s = min(1, s), вниз до 0,01, не меньше 0,01.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

KORNI = Path(__file__).resolve().parents[1]
CELI = {"S5": (1.8, 1.9), "S6": (3.7, 4.7)}
DOPUSK = [["R1_sharpe_ew", ">", 0.5], ["R2_sharpe_ew", ">", 0.5],
          ["R_sharpe_ew", ">", 1.0], ["R_vhodov", ">=", 200]]


def razmer(strategiya: str, r: float, d: float) -> float:
    t_r, t_d = CELI[strategiya]
    if r <= 0 or d <= 0:
        return 1.0
    a, b = t_r / r, t_d / d
    s = math.sqrt(a * b) if a <= b else 2.0 / (r / t_r + d / t_d)
    return max(0.01, math.floor(min(1.0, s) * 100 + 1e-9) / 100)


def main(iz: str, v: str, krug: int) -> None:
    stroki = list(csv.DictReader((KORNI / "cel" / "reestr.csv").open(encoding="utf-8")))
    var = []
    for s in stroki:
        if s["kartochka"] != iz or s["dopushchen"] != "1":
            continue
        op = json.loads(s["opisanie"])
        if float(op.get("razmer", 1.0)) != 1.0:
            continue
        k = razmer(s["strategiya"], float(s["R_dohodnost_pct"]), abs(float(s["R_prosadka_pct"])))
        var.append({"nomer": 1000 + int(s["nomer_v_kartochke"]), "opisanie": {**op, "razmer": k}})
        print(s["strategiya"], "№", s["nomer_v_kartochke"], "->", 1000 + int(s["nomer_v_kartochke"]), "razmer", k)
    kart = {"v": 1, "kartochka": v, "krug": krug, "dopusk": DOPUSK,
            "luchshij": {"po": "R_mera", "napravlenie": "min"}, "varianty": var}
    put = Path(__file__).with_name(f"{v}_varianty.json")
    put.write_text(json.dumps(kart, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(put.name, "двойников:", len(var))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
