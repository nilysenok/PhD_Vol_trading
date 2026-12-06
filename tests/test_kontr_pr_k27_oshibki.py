"""K27, G8: ошибки загрузки при `razryv_div` ≠ null — по списку контракта (`KARTOCHKA_15.md`); допустимое грузится; блок входит в хэш, `razryv_div = null` — нет: хэши всех карточек
кругов 1–14 равны записанным в `KRUG_<N>.csv` (столбец `hesh_varianta` посчитан кодом до K27)."""
import dataclasses
import json
from pathlib import Path

import pandas as pd
import pytest

import kontr_pr_k27 as K
from moex_volatility.kontr.pravila import krug, variant

DOC = Path(krug.VARIANTY).parent
NET = {"srednyaya": {"tip": "net"}, "max_bar": 20}


def karta(sid="S1", **kw):
    d = K.pravila_d()
    d.update(kw)
    return variant.iz_slovarya({"id": "n", "S1": d if sid == "S1" else K.pravila_d(), "S2": d if sid == "S2" else K.pravila_d(K.rd("srednyaya")), "den": "osnovnaya", "dividendy": True})


def test_dopustimoe_gruzitsya():
    for kw in ({}, {"razryv_div": K.rd(min_dolya=0.0, sdvig=10, min_razryv=-3.0, cel=0.01, okno=2)}, {"razryv_div": K.rd("srednyaya", okno=250)},
               {"razryv_div": {"min_dolya": 0.04, "sdvig": 3, "min_razryv": 0.0, "vyhod": "uroven", "cel": 0.5, "okno": 10}},
               {"rynok": {"rezhim": "vyshe", "tf": "1d", "okno": 200}}, {"trend": {"rezhim": "po_trendu", "tf": "1d", "okno": 200}},
               {"razryv_div": K.rd("srednyaya")}, {"razryv_div": {}}):
        assert karta(**kw).S1.razryv_div is not None
    assert karta("S2", razryv_div=K.rd("srednyaya")).S2.razryv_div.vyhod == "srednyaya" and karta().S1.razryv_div.vyhod == "uroven"
    assert karta(razryv_div=K.rd("srednyaya")).S1.razryv_div.vyhod == "srednyaya"      # у S1 допустимо srednyaya (и у S2 — uroven)
    assert karta("S2", razryv_div=K.rd("uroven")).S2.razryv_div.vyhod == "uroven"
    assert karta(razryv_div={}).S1.razryv_div == variant.rd.Razryv()                   # умолчания — «общие» карточки 15


@pytest.mark.parametrize("kw", [
    {"tf_signala": "1w"}, {"tf_vhoda": "1h", "tf_signala": "1h"}, {"tf_signala": "4h", "tf_vhoda": "1h"}, {"tf_signala": "10m", "tf_vhoda": "10m"},    # tf_signala или tf_vhoda не 1d
    {"napravleniya": "obe"},
    {"vhod": {"okno": 20, "porog": 2.0, "baza": "otnositelno_indeksa"}}, {"vhod": {"okno": 20, "porog": 2.0, "razvorot": True}},
    {"vyhod": {"srednyaya": {"tip": "z", "z": 0.5}, "max_bar": 20}}, {"vyhod": {"srednyaya": {"tip": "peresechenie"}, "max_bar": 20}},
    {"vyhod": {"srednyaya": {"tip": "net"}}},                                                                              # max_bar не задан
    {"vyhod": {**NET, "stop_atr": 2.0}}, {"vyhod": {**NET, "cel_atr": 2.0}},
    {"vyhod": {**NET, "stop_atr": 2.0, "cel_atr": 3.0, "chastichnyj": {"doliya": 0.5, "uroven_atr": 1.0}}}, {"vyhod": {**NET, "pauza": 2}},
    {"otbor": {"n_sil": 3}}, {"otbor": {"pribylnost": {"okno_let": 2, "min_summa": 0.0}}}, {"otbor": {"sila": "vyhod"}},
    {"ansambl": {"vhod.okno": [10, 20]}}, {"parametry": {"rezhim": "svoi", "setka": {"vhod.okno": [10, 20]}}},
    {"rang": {"period": "nedelya", "okno": 1, "n": 3, "sila": "z", "sila_okno": 60, "porog": None}},
    {"dop": {"rezhim_vol_max": 1.5}}, {"dop": {"rezhim_vol_min": 1.0}}, {"dop": {"serija": {"n": 5, "k": 3}}}, {"dop": {"cena_z": {"okno": 20, "porog": 1.0}}},
    {"obem": {"min_obem": {"okno": 4, "doli": 0.5}}}, {"obem": {"max_obem": {"okno": 4, "doli": 0.5}}}, {"obem": {"oborot": {"okno": 4, "min_rub": 1.0e6}}},
])
def test_vne_kontrakta_oshibka_zagruzki(kw):
    with pytest.raises(variant.VariantOshibka):
        karta(**kw)


@pytest.mark.parametrize("razryv", [
    K.rd(min_dolya=-0.01), K.rd(min_dolya=float("nan")), K.rd(sdvig=-1), K.rd(sdvig=11), K.rd(min_razryv=float("nan")), K.rd(min_razryv=float("inf")),
    K.rd("tochka"), K.rd(cel=0.0), K.rd(cel=-0.5), K.rd(cel=1.01), K.rd(okno=1), K.rd(okno=251),
    {**K.rd(), "sdvig": 1.5}, {**K.rd(), "okno": True}, {**K.rd(), "min_dolya": "0.02"}, {**K.rd(), "vyhod": None}, {**K.rd(), "lishnee": 1},
])
def test_znacheniya_razryv_div_vne_dopuska(razryv):
    with pytest.raises(variant.VariantOshibka):
        karta(razryv_div=razryv)


def test_hesh_vklyuchaet_blok_a_null_ne_vhodit():
    a, b = karta(), karta(razryv_div=K.rd(min_dolya=0.04))
    assert variant.hesh(a) != variant.hesh(b)
    for pole, znach in (("sdvig", 3), ("min_razryv", 1.0), ("vyhod", "srednyaya"), ("cel", 0.5), ("okno", 10)):
        assert variant.hesh(karta(razryv_div=K.rd(**{pole: znach}))) != variant.hesh(a), pole
    d = K.pravila_d()
    d["razryv_div"] = None
    d["vyhod"] = {"srednyaya": {"tip": "z", "z": 0.5}}
    bez = {k: v for k, v in d.items() if k != "razryv_div"}
    assert variant.hesh(variant.iz_slovarya({"id": "n", "S1": d, "S2": d})) == variant.hesh(variant.iz_slovarya({"id": "n", "S1": bez, "S2": bez}))
    assert "razryv_div" not in json.dumps(variant._bez_novyh_umolchanij(variant.v_slovar(variant.iz_slovarya({"id": "n", "S1": d, "S2": d}))))


def test_hesh_variantov_kartochek_1_14_raven_zapisannomu_v_tablicah():
    """Хэши прежних вариантов (круги 1–14) не меняются: сверка со столбцом `hesh_varianta` таблиц, посчитанным до K27 (в таблицах — первые 16 знаков)."""
    vsego = 0
    for n in range(1, 15):
        kart = json.loads((Path(krug.VARIANTY) / f"KARTOCHKA_{n}.json").read_text(encoding="utf-8"))
        zapisano = pd.read_csv(DOC / f"KRUG_{n}.csv").groupby("variant")["hesh_varianta"].agg(lambda s: set(s))
        for i in kart["varianty"]:
            v = variant.zagruzit(Path(krug.VARIANTY) / f"{i}.json")
            if "opredelenie" in kart:
                v = dataclasses.replace(v, dividendy=True)
            assert zapisano[i] == {variant.hesh(v)[:16]}, (n, i)
            vsego += 1
    assert vsego >= 300
