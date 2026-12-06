"""Сборщик `C8_varianty.json` из сетки карточки C8 (сетка объявлена в `C8.md` до счёта).

Запуск: python3 docs/plany/diap/kartochki/C8_gen.py  (пишет файл рядом; повтор даёт те же байты).
Источник сетки: `krugi/c8_analiz_S5.md` раздел 5 (№ 1–13) и `krugi/c8_analiz_S6.md` раздел 5 (A1–A14, U1–U11).
"""
from __future__ import annotations

import json
from pathlib import Path

DOPUSK = [["R1_sharpe_ew", ">", 0.5], ["R2_sharpe_ew", ">", 0.5],
          ["R_sharpe_ew", ">", 1.0], ["R_vhodov", ">=", 200]]
SMA50 = {"filtr_trend": "po_trendu", "trend_sma": 50}


def s5() -> list[dict]:
    b = {"strategiya": "S5", "tf": "H1", "rezhim": "proboj", "storony": "long", "perenos": True,
         "derzhat_dnej": 1, "vremya_vyhoda": "13:00", "vyhod_uroven": False, "urovni": ["R2"],
         "podtverzhdenie": True}
    m10 = {**b, "tf": "M10"}
    return [
        b,                                                       # 201
        {**b, "vremya_vyhoda": "11:00"},                         # 202
        {**b, "vremya_vyhoda": "15:00"},                         # 203
        {**b, **SMA50},                                          # 204
        {**b, "filtr_trend": "po_trendu", "trend_sma": 100},     # 205
        {**b, "vremya_vyhoda": "11:00", **SMA50},                # 206
        {**b, "vremya_vyhoda": "15:00", **SMA50},                # 207
        {**b, "stop_atr": 1.0},                                  # 208
        {**b, "filtr_rynok": "vyshe", "rynok_sma": 200},         # 209
        m10,                                                     # 210
        {**m10, "vremya_vyhoda": "11:00"},                       # 211
        {**m10, "vremya_vyhoda": "11:00", **SMA50},              # 212
        {**m10, **SMA50},                                        # 213
    ]


def s6() -> list[dict]:
    a1 = {"strategiya": "S6", "tf": "M10", "rezhim": "proboj", "storony": "long", "vwap": "den",
          "otkl_atr": 0.4, "filtr_obem": 2.0, "top_n": 3, "okno_vhoda": ["11:00", "17:00"],
          "perenos": True, "derzhat_dnej": 1, "vremya_vyhoda": "10:10", "vyhod_uroven": False}
    a2 = {**a1, "otkl_atr": 0.5}
    a3 = {**a1, "filtr_obem": 3.0}
    a4 = {**a1, "top_n": 5}
    a10 = {k: v for k, v in a1.items() if k != "top_n"}
    a14 = {"strategiya": "S6", "tf": "M10", "rezhim": "proboj", "storony": "long", "vwap": "den",
           "otkl_atr": 0.5, "filtr_obem": 2.0, "perenos": True, "derzhat_dnej": 1,
           "vremya_vyhoda": "11:00", "vyhod_uroven": False}
    a = [a1, a2, a3, a4, {**a1, "top_n": 4}, {**a1, "okno_vhoda": ["11:00", "16:00"]},   # 301-306
         {**a1, "vremya_vyhoda": "10:20"}, {**a1, "vremya_vyhoda": "11:00"},             # 307-308
         {**a1, "tf": "H1"}, a10, {**a1, "otkl_atr": 0.5, "filtr_obem": 3.0},            # 309-311
         {**a1, "otkl_atr": 0.5, "top_n": 5}, {**a1, "vremya_vyhoda": "10:00"}, a14]     # 312-314
    r = {"rezhim": "otskok", "storony": "long", "otkl_atr": 1.0, "filtr_obem": 2.0}
    r_bez = {"rezhim": "otskok", "storony": "long", "otkl_atr": 1.0}

    def u(baza: dict, vtor: dict, vp: float = 1.0) -> dict:
        return {**baza, "vtoroe": {"opisanie": vtor, "ves_pervogo": vp}}

    uu = [u(a1, r), u(a1, r_bez), u(a1, {**r_bez, "filtr_rynok": "vyshe"}),              # 315-317
          u(a1, {**r, "otkl_atr": 1.25}), u(a1, {**r, "otkl_atr": 0.75}),                # 318-319
          u(a1, {**r, "filtr_obem": 3.0}), u(a2, r), u(a3, r), u(a4, r),                 # 320-323
          u(a1, r, 0.5), u(a1, r, 0.7)]                                                  # 324-325
    return a + uu


def main() -> None:
    var = [{"nomer": 201 + i, "opisanie": o} for i, o in enumerate(s5())]
    var += [{"nomer": 301 + i, "opisanie": o} for i, o in enumerate(s6())]
    assert len(s5()) == 13 and len(s6()) == 25, (len(s5()), len(s6()))
    kart = {"v": 1, "kartochka": "C8", "krug": 8, "dopusk": DOPUSK, "varianty": var}
    put = Path(__file__).with_name("C8_varianty.json")
    put.write_text(json.dumps(kart, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(put.name, "S5:", len(s5()), "S6:", len(s6()))


if __name__ == "__main__":
    main()
