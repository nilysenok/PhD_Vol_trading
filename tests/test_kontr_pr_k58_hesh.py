"""K58: хэши вариантов кругов 1–40 равны записанным в таблицах; новые поля `razryv_otkr.porog_sigma`, `razryv_otkr.cel_sigma` и `ili` с `sila = kvantil` входят в хэш при значении и не входят при `null`;
описание полей полно и есть в `DVIZHOK.md`."""
import copy
import json

import pandas as pd
import pytest

import test_kontr_pr_k53_hesh as H53
from moex_volatility.kontr.pravila import variant

VAR, DOC = H53.VAR, H53.DOC
h = H53.h
PSIG = {"klass": "vysokaya", "dlinnye": 2.25, "korotkie": 1.75}
CSIG = {"klass": "vysokaya", "cel": 0.75}
KV = {"sila": "kvantil", "okno": 500, "porog_storon": {"dlinnye": 0.99, "korotkie": 0.98}}


def karta():
    return H53.karta("AR01")


def izm(d, sid="S1", blok=None, ili=None):
    d = copy.deepcopy(d)
    d[sid]["razryv_otkr"].update(blok or {})
    if ili is not None:
        d[sid]["razryv_otkr"]["ili"] = ili
    return d


def test_hesh_variantov_kartochek_1_40_raven_zapisannomu_v_tablicah():
    vsego = 0
    for n in range(1, 41):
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


@pytest.mark.parametrize("pole", ["porog_sigma", "cel_sigma"])
def test_null_polya_bloka_ne_vhodit_v_hesh(pole):
    d = karta()
    assert h(d) == h(izm(d, blok={pole: None})) == h(izm(d, "S2", blok={pole: None}))
    assert pole not in json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, blok={pole: None}))))


def test_vse_novye_null_odnovremenno_ne_menyayut_hesh():
    d = karta()
    assert h(d) == h(izm(d, blok={"porog_sigma": None, "cel_sigma": None}))


def test_znacheniya_vhodyat_v_hesh_i_razlichayutsya():
    d = karta()
    hs = {h(d)}
    bloki = [{"porog_sigma": PSIG}, {"porog_sigma": {**PSIG, "klass": "nizkaya"}}, {"porog_sigma": {**PSIG, "dlinnye": 2.5}}, {"porog_sigma": {**PSIG, "korotkie": 2.0}},
             {"cel_sigma": CSIG}, {"cel_sigma": {**CSIG, "klass": "nizkaya"}}, {"cel_sigma": {**CSIG, "cel": 0.65}}]
    for sid in ("S1", "S2"):
        for b in bloki:
            hs.add(h(izm(d, sid, blok=b)))
    assert len(hs) == 1 + 2 * len(bloki)


def test_kvantil_vhodit_v_hesh_i_razlichaetsya_ot_polosy_i_ot_svoih_znachenij():
    d = karta()
    hs = {h(d)}
    for sid in ("S1", "S2"):
        for ili in (KV, {**KV, "okno": 250}, {**KV, "porog_storon": {"dlinnye": 0.995, "korotkie": 0.99}}, {**KV, "porog_storon": {"dlinnye": 0.985, "korotkie": 0.975}}):
            hs.add(h(izm(d, sid, ili=ili)))
    assert len(hs) == 1 + 8
    s = json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, ili=KV))), sort_keys=True)
    assert '"sila": "kvantil"' in s and '"okno": 500' in s and "porog_sigma" not in s and "cel_sigma" not in s


def test_znachenie_vhodit_v_opisanie_bez_nulej_drugih_poley():
    d = karta()
    s = json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, blok={"porog_sigma": PSIG}))), sort_keys=True)
    assert '"porog_sigma": {"dlinnye": 2.25, "klass": "vysokaya", "korotkie": 1.75}' in s and "cel_sigma" not in s
    s = json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, blok={"cel_sigma": CSIG}))), sort_keys=True)
    assert '"cel_sigma": {"cel": 0.75, "klass": "vysokaya"}' in s and "porog_sigma" not in s


def test_opisanie_polej_polnoe_i_v_dokumente_k58():
    tekst = (DOC / "DVIZHOK.md").read_text(encoding="utf-8")
    puti = [p for p, _ in variant.opisanie_poley() if p.startswith(("razryv_otkr.porog_sigma", "razryv_otkr.cel_sigma"))]
    assert len(puti) == 5 and all(p in tekst for p in puti) and "Дополнение K58" in tekst
    assert "kvantil" in tekst and "kvantil" in dict(variant.opisanie_poley())["razryv_otkr.ili.sila"]
