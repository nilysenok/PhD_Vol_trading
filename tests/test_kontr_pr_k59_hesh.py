"""K59: хэши вариантов кругов 1–41 равны записанным в таблицах; новые поля `ves.tormoz`, `razryv_otkr.otrasl_odin`, `razryv_otkr.vchera_obem` входят в хэш при значении и не входят при `null`;
описание полей полно и есть в `DVIZHOK.md`."""
import copy
import json

import pandas as pd
import pytest

import test_kontr_pr_k53_hesh as H53
from moex_volatility.kontr.pravila import variant

VAR, DOC = H53.VAR, H53.DOC
h = H53.h
TOR = {"prosadka": 2.0, "koef": 0.5}
OD = {"gruppy": "otrasli", "porog": 1.0, "rezhim": "odin"}
VO = {"okno": 20, "maks": 1.5}


def karta():
    return H53.karta("AR01")


def izm(d, sid="S1", blok=None, ves=None):
    d = copy.deepcopy(d)
    d[sid]["razryv_otkr"].update(blok or {})
    d[sid]["ves"].update(ves or {})
    return d


def test_hesh_variantov_kartochek_1_41_raven_zapisannomu_v_tablicah():
    vsego = 0
    for n in range(1, 42):
        kart = json.loads((VAR / f"KARTOCHKA_{n}.json").read_text(encoding="utf-8"))
        zapisano = pd.read_csv(DOC / f"KRUG_{n}.csv").groupby("variant")["hesh_varianta"].agg(lambda s: set(s))
        for i in kart["varianty"]:
            if "sborka" in json.loads((VAR / f"{i}.json").read_text(encoding="utf-8")):
                continue
            v = variant.zagruzit(VAR / f"{i}.json")
            if "opredelenie" in kart:
                v = H53.dataclasses.replace(v, dividendy=True)
            assert zapisano[i] == {variant.hesh(v)[:16]}, (n, i)
            vsego += 1
    assert vsego >= 500


@pytest.mark.parametrize("pole", ["otrasl_odin", "vchera_obem"])
def test_null_polya_bloka_ne_vhodit_v_hesh(pole):
    d = karta()
    assert h(d) == h(izm(d, blok={pole: None})) == h(izm(d, "S2", blok={pole: None}))
    assert pole not in json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, blok={pole: None}))))


def test_null_tormoza_ne_vhodit_v_hesh():
    d = karta()
    assert h(d) == h(izm(d, ves={"tormoz": None})) == h(izm(d, "S2", ves={"tormoz": None}))
    assert "tormoz" not in json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, ves={"tormoz": None}))))


def test_vse_novye_null_odnovremenno_ne_menyayut_hesh():
    d = karta()
    assert h(d) == h(izm(d, blok={"otrasl_odin": None, "vchera_obem": None}, ves={"tormoz": None}))


def test_znacheniya_vhodyat_v_hesh_i_razlichayutsya():
    d = karta()
    hs = {h(d)}
    bloki = [{"blok": {"otrasl_odin": OD}}, {"blok": {"otrasl_odin": {**OD, "porog": 1.5}}}, {"blok": {"otrasl_odin": {**OD, "rezhim": "vmeste"}}}, {"blok": {"otrasl_odin": {**OD, "gruppy": "pary"}}},
             {"blok": {"vchera_obem": VO}}, {"blok": {"vchera_obem": {**VO, "maks": 2.0}}}, {"blok": {"vchera_obem": {"okno": 20, "min": 1.5}}}, {"blok": {"vchera_obem": {**VO, "okno": 10}}},
             {"ves": {"tormoz": TOR}}, {"ves": {"tormoz": {**TOR, "prosadka": 1.0}}}, {"ves": {"tormoz": {**TOR, "koef": 0.75}}}]
    for sid in ("S1", "S2"):
        for b in bloki:
            hs.add(h(izm(d, sid, **b)))
    assert len(hs) == 1 + 2 * len(bloki)


def test_znachenie_vhodit_v_opisanie_bez_nulej_drugih_poley():
    d = karta()
    s = json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, ves={"tormoz": TOR}))), sort_keys=True)
    assert '"tormoz": {"koef": 0.5, "prosadka": 2.0}' in s and "otrasl_odin" not in s and "vchera_obem" not in s
    s = json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, blok={"otrasl_odin": OD}))), sort_keys=True)
    assert '"otrasl_odin": {"gruppy": "otrasli", "porog": 1.0, "rezhim": "odin"}' in s and "tormoz" not in s and "vchera_obem" not in s
    s = json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, blok={"vchera_obem": VO}))), sort_keys=True)
    assert '"vchera_obem": {"maks": 1.5, "min": null, "okno": 20}' in s and "otrasl_odin" not in s


def test_opisanie_polej_polnoe_i_v_dokumente_k59():
    tekst = (DOC / "DVIZHOK.md").read_text(encoding="utf-8")
    puti = [p for p, _ in variant.opisanie_poley() if p.startswith(("ves.tormoz", "razryv_otkr.otrasl_odin", "razryv_otkr.vchera_obem"))]
    assert len(puti) == 8 and all(p in tekst for p in puti) and "Дополнение K59" in tekst
