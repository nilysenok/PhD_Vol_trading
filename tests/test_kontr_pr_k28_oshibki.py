"""K28, G8: ошибки загрузки блоков `nochnoj` и `razryv_otkr` — по спискам контрактов (`KARTOCHKA_16.md`, `KARTOCHKA_17.md`); допустимое грузится; блоки входят в хэш, `null` — нет;
хэши всех карточек кругов 1–15 равны записанным в `KRUG_<N>.csv`; примеры JSON из `DVIZHOK.md` читаются."""
import dataclasses
import json
import re
from pathlib import Path

import pandas as pd
import pytest

import kontr_pr_k28 as K
from moex_volatility.kontr.pravila import krug, variant

DOC = Path(krug.VARIANTY).parent
NET = {"srednyaya": {"tip": "net"}}
BL = {"nochnoj": K.nj, "razryv_otkr": K.ro}


def karta(imya, sid="S1", blok=None, den="osnovnaya", **kw):
    """Вариант с блоком в `sid` (в другом наборе — тот же блок с нужной `sila`); kw перекрывают поля набора правил."""
    blok = BL[imya]() if blok is None else blok
    s1 = K.pravila_d(imya, blok, **kw)
    s2 = K.pravila_d(imya, {**blok, "sila": "polosa"}, **kw)
    return variant.iz_slovarya({"id": "n", "S1": s1, "S2": s2, "den": den, "dividendy": True})


def test_dopustimoe_gruzitsya():
    for blok in (K.nj(), K.nj(okno=250, porog=0.01), K.nj(vyhod="bar", vyhod_vremya="09:50"), K.nj(vyhod="bar", vyhod_vremya="18:50"), {}):
        assert karta("nochnoj", blok=blok).S1.nochnoj is not None
    for blok in (K.ro(), K.ro(cel=1.0), K.ro(cel=0.01, vyhod_vremya="11:50"), K.ro(okno=5, vyhod_vremya="09:50"), K.ro(vyhod_vremya="18:50"), {}):
        assert karta("razryv_otkr", blok=blok).S1.razryv_otkr is not None
    assert karta("nochnoj", blok={}).S1.nochnoj == variant.nj.Nochnoj() and karta("razryv_otkr", blok={}).S1.razryv_otkr == variant.ro.RazryvOtkr()
    assert karta("razryv_otkr", napravleniya="dlinnye").S1.razryv_otkr is not None and karta("nochnoj", rynok={"rezhim": "vyshe", "tf": "1d", "okno": 200}).S1.nochnoj is not None
    assert karta("razryv_otkr", trend={"rezhim": "po_trendu", "tf": "1d", "okno": 200}).S2.razryv_otkr.sila == "polosa"


OBSCHIE = [
    {"tf_signala": "1d", "tf_vhoda": "1d"}, {"tf_signala": "1h", "tf_vhoda": "10m"}, {"tf_signala": "10m", "tf_vhoda": "1h"}, {"tf_signala": "1w", "tf_vhoda": "1d"},
    {"sessii": "vse"}, {"vhod": {"okno": 20, "porog": 2.0, "baza": "otnositelno_indeksa"}}, {"vhod": {"okno": 20, "porog": 2.0, "razvorot": True}},
    {"vyhod": {"srednyaya": {"tip": "z", "z": 0.5}}}, {"vyhod": {**NET, "max_bar": 5}}, {"vyhod": {**NET, "stop_atr": 2.0}}, {"vyhod": {**NET, "cel_atr": 2.0}},
    {"vyhod": {**NET, "stop_atr": 2.0, "cel_atr": 3.0, "chastichnyj": {"doliya": 0.5, "uroven_atr": 1.0}}}, {"vyhod": {**NET, "pauza": 2}},
    {"otbor": {"n_sil": 3}}, {"otbor": {"pribylnost": {"okno_let": 2, "min_summa": 0.0}}}, {"otbor": {"sila": "vyhod"}},
    {"ansambl": {"vhod.okno": [10, 20]}}, {"parametry": {"rezhim": "svoi", "setka": {"vhod.okno": [10, 20]}}},
    {"rang": {"period": "nedelya", "okno": 1, "n": 3, "sila": "z", "sila_okno": 60, "porog": None}},
    {"razryv_div": {"min_dolya": 0.02, "sdvig": 0, "min_razryv": 0.5, "vyhod": "uroven", "cel": 1.0, "okno": 20}},
    {"dop": {"rezhim_vol_max": 1.5}}, {"dop": {"serija": {"n": 5, "k": 3}}}, {"dop": {"cena_z": {"okno": 20, "porog": 1.0}}},
    {"obem": {"min_obem": {"okno": 4, "doli": 0.5}}}, {"obem": {"oborot": {"okno": 4, "min_rub": 1.0e6}}},
]


@pytest.mark.parametrize("imya", ["nochnoj", "razryv_otkr"])
@pytest.mark.parametrize("kw", OBSCHIE, ids=lambda k: next(iter(k)) + ":" + json.dumps(next(iter(k.values())))[:30])
def test_vne_kontrakta_oshibka_zagruzki(imya, kw):
    with pytest.raises(variant.VariantOshibka):
        karta(imya, **kw)


def test_den_ne_osnovnaya_i_drugoj_blok_i_napravleniya():
    for imya in BL:
        with pytest.raises(variant.VariantOshibka):
            karta(imya, den="fajl")
    with pytest.raises(variant.VariantOshibka):
        karta("nochnoj", napravleniya="obe")
    drugoj = {"nochnoj": K.ro(), "razryv_otkr": K.nj()}
    for imya in BL:
        with pytest.raises(variant.VariantOshibka):
            karta(imya, **{[k for k in BL if k != imya][0]: drugoj[imya]})


@pytest.mark.parametrize("blok", [
    K.nj(okno=4), K.nj(okno=251), K.nj(porog=0.0), K.nj(porog=-1.0), K.nj(porog=float("nan")), K.nj(sila="x"), K.nj(vyhod="x"), K.nj(vyhod="bar"), K.nj(vyhod_vremya="10:40"),
    K.nj(vyhod="bar", vyhod_vremya="09:40"), K.nj(vyhod="bar", vyhod_vremya="19:00"), K.nj(vyhod="bar", vyhod_vremya="10:05"), K.nj(vyhod="bar", vyhod_vremya="10:4"),
    K.nj(vyhod="bar", vyhod_vremya="25:00"), K.nj(vyhod="bar", vyhod_vremya="10:60"), {**K.nj(), "okno": 5.5}, {**K.nj(), "okno": True}, {**K.nj(), "porog": "1.5"}, {**K.nj(), "lishnee": 1},
])
def test_znacheniya_nochnoj_vne_dopuska(blok):
    with pytest.raises(variant.VariantOshibka):
        karta("nochnoj", blok=blok)


@pytest.mark.parametrize("blok", [
    K.ro(okno=4), K.ro(okno=251), K.ro(porog=0.0), K.ro(porog=-1.0), K.ro(porog=float("inf")), K.ro(sila="x"), K.ro(cel=0.0), K.ro(cel=-0.1), K.ro(cel=1.01), K.ro(cel=float("nan")),
    K.ro(vyhod_vremya="09:40"), K.ro(vyhod_vremya="19:00"), K.ro(vyhod_vremya="10:05"), K.ro(vyhod_vremya="1040"), K.ro(vyhod_vremya=1040), {**K.ro(), "cel": "0.5"}, {**K.ro(), "lishnee": 1},
])
def test_znacheniya_razryv_otkr_vne_dopuska(blok):
    with pytest.raises(variant.VariantOshibka):
        karta("razryv_otkr", blok=blok)


SILY_RO_S2 = ("z", "polosa", "polosa_razryva", "polosa_10m", "polosa_doh")     # допустимые у S2 блока razryv_otkr после K42
SILY_ESCHE = ("z", "polosa", "polosa_razryva", "polosa_10m", "polosa_doh", "x")


def _zagruzit(imya, sila_s1, sila_s2):
    return variant.iz_slovarya({"id": "n", "S1": K.pravila_d(imya, BL[imya](sila_s1)), "S2": K.pravila_d(imya, BL[imya](sila_s2)), "den": "osnovnaya"})


def test_dopustimye_sily_po_strategiyam():
    """Контракт после K42: nochnoj — S1 только z, S2 только polosa; razryv_otkr — S1 только z, S2 любая из SILY_RO_S2. Остальное и неизвестное — ошибка."""
    for imya in BL:
        for sila in SILY_ESCHE:                                  # S1: допустима только z (S2 при этом допустима)
            if sila == "z":
                assert _zagruzit(imya, sila, "polosa") is not None
            else:
                with pytest.raises(variant.VariantOshibka):
                    _zagruzit(imya, sila, "polosa")
        dop_s2 = ("polosa",) if imya == "nochnoj" else SILY_RO_S2
        for sila in SILY_ESCHE:                                  # S2: допустимы только перечисленные
            if sila in dop_s2:
                assert _zagruzit(imya, "z", sila) is not None
            else:
                with pytest.raises(variant.VariantOshibka):
                    _zagruzit(imya, "z", sila)
        with pytest.raises(variant.VariantOshibka):              # прежняя проверка: polosa у обеих и z у обеих при запрете
            _zagruzit(imya, "polosa", "polosa")
    assert _zagruzit("razryv_otkr", "z", "z").S2.razryv_otkr.sila == "z"
    with pytest.raises(variant.VariantOshibka):
        _zagruzit("nochnoj", "z", "z")


def test_hesh_vklyuchaet_blok_a_null_ne_vhodit():
    for imya, pola in (("nochnoj", (("okno", 10), ("porog", 2.0), ("sila", "polosa"), ("vyhod", "bar"))), ("razryv_otkr", (("okno", 10), ("porog", 2.0), ("cel", 0.5), ("vyhod_vremya", "11:50")))):
        a = karta(imya)
        for pole, znach in pola:
            blok = {**BL[imya](), pole: znach}
            if pole == "vyhod":
                blok["vyhod_vremya"] = "10:40"
            if pole != "sila":
                assert variant.hesh(karta(imya, blok=blok)) != variant.hesh(a), (imya, pole)
        d = K.pravila_d(imya, None)
        d["vyhod"] = {"srednyaya": {"tip": "z", "z": 0.5}}
        bez = {k: v for k, v in d.items() if k != imya}
        assert variant.hesh(variant.iz_slovarya({"id": "n", "S1": d, "S2": d})) == variant.hesh(variant.iz_slovarya({"id": "n", "S1": bez, "S2": bez}))
        assert imya not in json.dumps(variant._bez_novyh_umolchanij(variant.v_slovar(variant.iz_slovarya({"id": "n", "S1": d, "S2": d}))))
    assert variant.hesh(karta("nochnoj")) != variant.hesh(karta("razryv_otkr"))


def test_hesh_variantov_kartochek_1_15_raven_zapisannomu_v_tablicah():
    """Хэши прежних вариантов (круги 1–15) не меняются: сверка со столбцом `hesh_varianta` таблиц, посчитанным до K28 (в таблицах — первые 16 знаков)."""
    vsego = 0
    for n in range(1, 16):
        kart = json.loads((Path(krug.VARIANTY) / f"KARTOCHKA_{n}.json").read_text(encoding="utf-8"))
        zapisano = pd.read_csv(DOC / f"KRUG_{n}.csv").groupby("variant")["hesh_varianta"].agg(lambda s: set(s))
        for i in kart["varianty"]:
            v = variant.zagruzit(Path(krug.VARIANTY) / f"{i}.json")
            if "opredelenie" in kart:
                v = dataclasses.replace(v, dividendy=True)
            assert zapisano[i] == {variant.hesh(v)[:16]}, (n, i)
            vsego += 1
    assert vsego >= 300


def test_primery_json_iz_dvizhok_chitayutsya():
    tekst = (DOC / "DVIZHOK.md").read_text(encoding="utf-8")
    primery = [json.loads(b) for b in re.findall(r"```json\n(.*?)\n```", tekst, flags=re.S) if '"primer_k28' in b]
    assert len(primery) == 2
    for p in primery:
        assert (variant.iz_slovarya(p).S1.nochnoj or variant.iz_slovarya(p).S1.razryv_otkr) is not None
