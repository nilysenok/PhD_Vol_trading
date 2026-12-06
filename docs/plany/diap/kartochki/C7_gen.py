"""Сборщик `C7_varianty.json` из сетки карточки C7 (сетка объявлена в `C7.md` до счёта).

Запуск: python3 docs/plany/diap/kartochki/C7_gen.py  (пишет файл рядом; повтор даёт те же байты).
"""
from __future__ import annotations

import json
from pathlib import Path

FILTRY = [
    {},
    {"filtr_obem": 2.0},
    {"filtr_trend": "po_trendu"},
    {"filtr_rynok": "vyshe"},
    {"filtr_shirina": 3},
    {"filtr_obem": 2.0, "filtr_shirina": 3},
]
DOPUSK = [["R1_sharpe_ew", ">", 0.5], ["R2_sharpe_ew", ">", 0.5],
          ["R_sharpe_ew", ">", 1.0], ["R_vhodov", ">=", 200]]


def s5() -> list[dict]:
    a = {"strategiya": "S5", "rezhim": "proboj", "storony": "long", "perenos": True,
         "derzhat_dnej": 1, "vyhod_uroven": False}
    v: list[dict] = []
    for ur in (["R1"], ["R2"]):                       # семейство A: 1-24
        for tf in ("H1", "M10"):
            for f in FILTRY:
                v.append({**a, "urovni": ur, "tf": tf, **f})
    r2 = {**a, "urovni": ["R2"]}
    for tf in ("H1", "M10"):                          # B: 25-28
        for f in FILTRY[:2]:
            v.append({**r2, "tf": tf, "vremya_vyhoda": "10:00", **f})
    c = {"strategiya": "S5", "rezhim": "proboj", "storony": "long", "urovni": ["R2"]}
    v.append({**c, "tf": "H1", "vyhod_uroven": False})    # C: 29-31
    v.append({**c, "tf": "M10", "vyhod_uroven": False})
    v.append({**c, "tf": "M10", "vyhod_uroven": True})
    d = {"strategiya": "S5", "rezhim": "otskok"}          # D: 32-36
    v.append({**d, "storony": "obe", "urovni": ["S1", "R1"], "tf": "H1"})
    v.append({**d, "storony": "long", "urovni": ["S2", "S1"], "tf": "H1"})
    v.append({**d, "storony": "long", "urovni": ["S2", "S1"], "tf": "M10"})
    v.append({**d, "storony": "long", "urovni": ["S1"], "tf": "H1", "perenos": True, "derzhat_dnej": 1})
    v.append({**d, "storony": "long", "urovni": ["S2"], "tf": "M10", "filtr_trend": "po_trendu"})
    h1 = {**r2, "tf": "H1"}
    for e in ({"stop_atr": 1.0}, {"stop_atr": 2.0}, {"cel_atr": 2.0},  # E: 37-40
              {"stop_atr": 1.0, "cel_atr": 3.0}):
        v.append({**h1, **e})
    v.append({**h1, "top_n": 3})                          # F: 41-43
    v.append({**h1, "top_n": 5})
    v.append({**h1, "top_n": 5, "ves": "1/N"})
    v.append({**h1, "derzhat_dnej": 2})                   # G: 44-45
    v.append({**r2, "tf": "M10", "derzhat_dnej": 2})
    v.append({**a, "storony": "obe", "urovni": ["S2", "R2"], "tf": "H1"})  # H: 46
    return v


def s6() -> list[dict]:
    a = {"strategiya": "S6", "rezhim": "proboj", "storony": "long", "perenos": True,
         "derzhat_dnej": 1, "vyhod_uroven": False}
    v: list[dict] = []
    for vw in ("den", "ned"):                         # A: 101-132
        for k in (0.5, 1.0):
            for tf in ("H1", "M10"):
                for f in (FILTRY[0], FILTRY[1], FILTRY[2], FILTRY[4]):
                    v.append({**a, "vwap": vw, "otkl_atr": k, "tf": tf, **f})
    b = {"strategiya": "S6", "rezhim": "otskok", "storony": "long", "vwap": "den"}
    for k in (0.5, 1.0, 1.5):                         # B: 133-144
        for tf in ("H1", "M10"):
            for f in (FILTRY[0], FILTRY[2]):
                v.append({**b, "otkl_atr": k, "tf": tf, **f})
    cp = {"strategiya": "S6", "rezhim": "otskok", "storony": "long", "perenos": True, "derzhat_dnej": 1}
    v.append({**cp, "vwap": "den", "otkl_atr": 1.0, "tf": "M10"})    # C: 145-150
    v.append({**cp, "vwap": "den", "otkl_atr": 1.5, "tf": "M10"})
    v.append({**cp, "vwap": "ned", "otkl_atr": 2.0, "tf": "H1"})
    v.append({**cp, "vwap": "ned", "otkl_atr": 2.0, "tf": "M10"})
    v.append({**cp, "vwap": "mes", "otkl_atr": 3.0, "tf": "H1"})
    v.append({**cp, "vwap": "mes", "otkl_atr": 3.0, "tf": "M10"})
    d = {"strategiya": "S6", "rezhim": "otskok", "storony": "obe", "vwap": "den"}
    v.append({**d, "otkl_atr": 1.0, "tf": "H1"})          # D: 151-153
    v.append({**d, "otkl_atr": 2.0, "tf": "H1"})
    v.append({**d, "otkl_atr": 1.0, "tf": "M10"})
    e = {**b, "otkl_atr": 1.0, "tf": "M10"}
    v.append({**e, "stop_atr": 1.0})                      # E: 154-155
    v.append({**e, "vyhod_uroven": False, "cel_atr": 1.0})
    f6 = {"strategiya": "S6", "rezhim": "proboj", "storony": "long", "vwap": "den", "otkl_atr": 0.5}
    v.append({**f6, "tf": "H1", "vyhod_uroven": False})   # F: 156-158
    v.append({**f6, "tf": "M10", "vyhod_uroven": False})
    v.append({**f6, "tf": "M10", "vyhod_uroven": True})
    g = {**a, "vwap": "den", "otkl_atr": 0.5, "tf": "H1"}
    v.append({**g, "top_n": 3})                           # G: 159-160
    v.append({**g, "top_n": 5})
    return v


def main() -> None:
    var = [{"nomer": i + 1, "opisanie": o} for i, o in enumerate(s5())]
    var += [{"nomer": 101 + i, "opisanie": o} for i, o in enumerate(s6())]
    assert len(s5()) == 46 and len(s6()) == 60, (len(s5()), len(s6()))
    kart = {"v": 1, "kartochka": "C7", "krug": 7, "dopusk": DOPUSK,
            "luchshij": {"po": "R_mera", "napravlenie": "min"}, "varianty": var}
    put = Path(__file__).with_name("C7_varianty.json")
    put.write_text(json.dumps(kart, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(put.name, "S5:", len(s5()), "S6:", len(s6()))


if __name__ == "__main__":
    main()
