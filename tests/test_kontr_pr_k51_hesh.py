"""K51: хэши вариантов кругов 1–34 равны записанным в таблицах; новые поля `ves.storony`, `razryv_otkr.cel_posle`, `oborot_rang`, `mediana_maks` в хэш входят при значении и не входят при `null`."""
import copy
import dataclasses
import json
from pathlib import Path

import pandas as pd
import pytest

from moex_volatility.kontr.pravila import krug, variant

VAR = Path(krug.VARIANTY)
DOC = VAR.parent
NOVYE = ("cel_posle", "oborot_rang", "mediana_maks")
ST = {"dlinnye": 0.5, "korotkie": 1.5}


def karta(imya="AJ01"):
    return json.loads((VAR / f"{imya}.json").read_text(encoding="utf-8"))


def izm(d, sid="S1", blok=None, ves=None):
    d = copy.deepcopy(d)
    d[sid]["razryv_otkr"].update(blok or {})
    d[sid]["ves"].update(ves or {})
    return d


def h(d):
    return variant.hesh(variant.iz_slovarya(d))


def test_hesh_variantov_kartochek_1_34_raven_zapisannomu_v_tablicah():
    vsego = 0
    for n in range(1, 35):
        kart = json.loads((VAR / f"KARTOCHKA_{n}.json").read_text(encoding="utf-8"))
        zapisano = pd.read_csv(DOC / f"KRUG_{n}.csv").groupby("variant")["hesh_varianta"].agg(lambda s: set(s))
        for i in kart["varianty"]:
            if "sborka" in json.loads((VAR / f"{i}.json").read_text(encoding="utf-8")):
                continue
            v = variant.zagruzit(VAR / f"{i}.json")
            if "opredelenie" in kart:
                v = dataclasses.replace(v, dividendy=True)
            assert zapisano[i] == {variant.hesh(v)[:16]}, (n, i)
            vsego += 1
    assert vsego >= 500


@pytest.mark.parametrize("pole", NOVYE)
def test_null_polya_ne_vhodit_v_hesh(pole):
    d = karta()
    assert h(d) == h(izm(d, blok={pole: None})) == h(izm(d, "S2", blok={pole: None}))
    assert pole not in json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, blok={pole: None}))))


def test_ves_storony_null_ne_vhodit_v_hesh():
    d = karta()
    assert h(d) == h(izm(d, ves={"storony": None}))
    assert "storony" not in json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, ves={"storony": None}))))


def test_vse_chetyre_null_odnovremenno_ne_menyayut_hesh():
    d = karta()
    assert h(d) == h(izm(d, blok={k: None for k in NOVYE}, ves={"storony": None}))


def test_znacheniya_vhodyat_v_hesh_i_razlichayutsya():
    d = karta()
    hs = {h(d)}
    znach = [{"cel_posle": {"vremya": "12:00", "cel": 0.25}}, {"cel_posle": {"vremya": "14:00", "cel": 0.25}}, {"cel_posle": {"vremya": "12:00", "cel": 0.4}},
             {"oborot_rang": {"okno": 60, "luchshie": 12}}, {"oborot_rang": {"okno": 60, "luchshie": 8}}, {"oborot_rang": {"okno": 60, "hudshie": 9}}, {"oborot_rang": {"okno": 20, "hudshie": 9}},
             {"mediana_maks": 1.0}, {"mediana_maks": 0.5}]
    for blok in znach:
        for sid in ("S1", "S2"):
            hs.add(h(izm(d, sid, blok=blok)))
    for st in (ST, {"dlinnye": 1.5, "korotkie": 0.5}, {"dlinnye": 1.0, "korotkie": 1.7}):
        for sid in ("S1", "S2"):
            hs.add(h(izm(d, sid, ves={"storony": st})))
    assert len(hs) == 1 + 2 * (len(znach) + 3)


def test_znachenie_vhodit_v_opisanie_bez_nulej_drugih_poley():
    d = karta()
    s = json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, blok={"oborot_rang": {"okno": 60, "luchshie": 8}}))), sort_keys=True)
    assert '"oborot_rang": {"hudshie": null, "luchshie": 8, "okno": 60}' in s and "cel_posle" not in s and "mediana_maks" not in s and "storony" not in s
