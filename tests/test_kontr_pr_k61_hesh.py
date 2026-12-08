"""K61: хэши вариантов кругов 1–43 равны записанным в таблицах; новые поля `razryv_otkr.dobor`, `razryv_otkr.tolpa` входят в хэш при значении и не входят при `null`;
описание полей полно и есть в `DVIZHOK.md`."""
import copy
import json

import pandas as pd
import pytest

import test_kontr_pr_k53_hesh as H53
from moex_volatility.kontr.pravila import variant

VAR, DOC = H53.VAR, H53.DOC
h = H53.h
DOB = {"shag": 0.5, "dolya": 0.3}
TOL = {"brat": 2}
NULI = {"dobor": None, "tolpa": None}


def karta():
    return H53.karta("AR01")


def izm(d, sid="S1", blok=None):
    d = copy.deepcopy(d)
    d[sid]["razryv_otkr"].update(blok or {})
    return d


def test_hesh_variantov_kartochek_1_43_raven_zapisannomu_v_tablicah():
    vsego = 0
    for n in range(1, 44):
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


@pytest.mark.parametrize("pole", ["dobor", "tolpa"])
def test_null_polya_bloka_ne_vhodit_v_hesh(pole):
    d = karta()
    assert h(d) == h(izm(d, blok={pole: None})) == h(izm(d, "S2", blok={pole: None}))
    assert pole not in json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, blok={pole: None}))))


def test_vse_novye_null_odnovremenno_ne_menyayut_hesh():
    d = karta()
    assert h(d) == h(izm(d, blok=NULI)) == h(izm(izm(d, blok=NULI), "S2", blok=NULI))


def test_znacheniya_vhodyat_v_hesh_i_razlichayutsya():
    d = karta()
    hs = {h(d)}
    bloki = [{"dobor": DOB}, {"dobor": {**DOB, "shag": 1.0}}, {"dobor": {**DOB, "dolya": 0.15}}, {"tolpa": TOL}, {"tolpa": {"brat": 1}}, {"tolpa": {"brat": 3}}]
    for sid in ("S1", "S2"):
        for b in bloki:
            hs.add(h(izm(d, sid, blok=b)))
    assert len(hs) == 1 + 2 * len(bloki)


def test_znachenie_vhodit_v_opisanie_bez_nulej_drugih_poley():
    d = karta()
    s = json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, blok={"dobor": DOB}))), sort_keys=True)
    assert '"dobor": {"dolya": 0.3, "shag": 0.5}' in s and "tolpa" not in s
    s = json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, blok={"tolpa": TOL}))), sort_keys=True)
    assert '"tolpa": {"brat": 2}' in s and "dobor" not in s


def test_opisanie_polej_polnoe_i_v_dokumente_k61():
    tekst = (DOC / "DVIZHOK.md").read_text(encoding="utf-8")
    puti = [p for p, _ in variant.opisanie_poley() if p.startswith(("razryv_otkr.dobor", "razryv_otkr.tolpa"))]
    assert len(puti) == 3 and all(p in tekst for p in puti) and "Дополнение K61" in tekst
