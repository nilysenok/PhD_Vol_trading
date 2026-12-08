"""K60: хэши вариантов кругов 1–42 равны записанным в таблицах; новые поля `razryv_otkr.sklonnost`, `bez_bumag`, `filtr_korotkih` входят в хэш при значении и не входят при `null`;
описание полей полно и есть в `DVIZHOK.md`."""
import copy
import json

import pandas as pd
import pytest

import test_kontr_pr_k53_hesh as H53
from moex_volatility.kontr.pravila import variant

VAR, DOC = H53.VAR, H53.DOC
h = H53.h
SK = {"okno": 250, "maks": -0.05}
FK = {"vid": "trend", "okno": 50, "znak": "nizhe"}
BB = ["MTLR", "OGKB"]
NULI = {"sklonnost": None, "bez_bumag": None, "filtr_korotkih": None}


def karta():
    return H53.karta("AR01")


def izm(d, sid="S1", blok=None):
    d = copy.deepcopy(d)
    d[sid]["razryv_otkr"].update(blok or {})
    return d


def test_hesh_variantov_kartochek_1_42_raven_zapisannomu_v_tablicah():
    vsego = 0
    for n in range(1, 43):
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


@pytest.mark.parametrize("pole", ["sklonnost", "bez_bumag", "filtr_korotkih"])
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
    bloki = [{"sklonnost": SK}, {"sklonnost": {**SK, "maks": -0.1}}, {"sklonnost": {**SK, "okno": 125}},
             {"bez_bumag": BB}, {"bez_bumag": ["MTLR"]}, {"bez_bumag": ["OGKB", "MTLR"]},
             {"filtr_korotkih": FK}, {"filtr_korotkih": {**FK, "znak": "vyshe"}}, {"filtr_korotkih": {**FK, "vid": "rynok"}}, {"filtr_korotkih": {**FK, "okno": 100}}]
    for sid in ("S1", "S2"):
        for b in bloki:
            hs.add(h(izm(d, sid, blok=b)))
    assert len(hs) == 1 + 2 * len(bloki)                                          # в том числе: порядок тикеров входит в хэш; список S1 и S2 — разные варианты


def test_znachenie_vhodit_v_opisanie_bez_nulej_drugih_poley():
    d = karta()
    s = json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, blok={"bez_bumag": BB}))), sort_keys=True)
    assert '"bez_bumag": ["MTLR", "OGKB"]' in s and "sklonnost" not in s and "filtr_korotkih" not in s
    s = json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, blok={"sklonnost": SK}))), sort_keys=True)
    assert '"sklonnost": {"maks": -0.05, "okno": 250}' in s and "bez_bumag" not in s and "filtr_korotkih" not in s
    s = json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, blok={"filtr_korotkih": FK}))), sort_keys=True)
    assert '"filtr_korotkih": {"okno": 50, "vid": "trend", "znak": "nizhe"}' in s and "sklonnost" not in s


def test_opisanie_polej_polnoe_i_v_dokumente_k60():
    tekst = (DOC / "DVIZHOK.md").read_text(encoding="utf-8")
    puti = [p for p, _ in variant.opisanie_poley() if p.startswith(("razryv_otkr.sklonnost", "razryv_otkr.bez_bumag", "razryv_otkr.filtr_korotkih"))]
    assert len(puti) == 6 and all(p in tekst for p in puti) and "Дополнение K60" in tekst
