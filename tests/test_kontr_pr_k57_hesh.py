"""K57: хэши вариантов кругов 1–39 равны записанным в таблицах; новые поля `ves.po_sigme`, `razryv_otkr.otbor_po_itogu`, `razryv_otkr.pauza_bumagi` входят в хэш при значении и не входят при `null`;
описание полей полно и есть в `DVIZHOK.md`."""
import copy
import json

import pandas as pd
import pytest

import test_kontr_pr_k53_hesh as H53
from moex_volatility.kontr.pravila import variant

VAR, DOC = H53.VAR, H53.DOC
h, karta = H53.h, H53.karta
PO = {"okno": 20, "znak": "obratno", "predel": 1.3}


def izm(d, sid="S1", blok=None, ves=None):
    d = copy.deepcopy(d)
    d[sid]["razryv_otkr"].update(blok or {})
    if ves is not None:
        d[sid]["ves"] = ves
    return d


def test_hesh_variantov_kartochek_1_39_raven_zapisannomu_v_tablicah():
    vsego = 0
    for n in range(1, 40):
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


@pytest.mark.parametrize("pole", ["otbor_po_itogu", "pauza_bumagi"])
def test_null_polya_bloka_ne_vhodit_v_hesh(pole):
    d = karta()
    assert h(d) == h(izm(d, blok={pole: None})) == h(izm(d, "S2", blok={pole: None}))
    assert pole not in json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, blok={pole: None}))))


def test_null_po_sigme_ne_vhodit_v_hesh():
    d = karta()
    assert d["S1"]["ves"] == {"mnozhitel": 2.5}
    assert h(d) == h(izm(d, ves={"mnozhitel": 2.5, "po_sigme": None})) == h(izm(d, "S2", ves={"mnozhitel": 2.1, "po_sigme": None}))
    assert "po_sigme" not in json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, ves={"mnozhitel": 2.5, "po_sigme": None}))))


def test_vse_novye_null_odnovremenno_ne_menyayut_hesh():
    d = karta()
    assert h(d) == h(izm(d, blok={"otbor_po_itogu": None, "pauza_bumagi": None}, ves={"mnozhitel": 2.5, "po_sigme": None}))


def test_znacheniya_vhodyat_v_hesh_i_razlichayutsya():
    d = karta()
    hs = {h(d)}
    bloki = [{"otbor_po_itogu": {"min_sdelok": m}} for m in (2, 3, 5)] + [{"pauza_bumagi": k} for k in (2, 5, 10)]
    ves = [{"mnozhitel": 2.5, "po_sigme": PO}, {"mnozhitel": 2.5, "po_sigme": {**PO, "znak": "pryamo"}}, {"mnozhitel": 2.5, "po_sigme": {**PO, "predel": 1.15}},
           {"mnozhitel": 2.5, "po_sigme": {**PO, "okno": 40}}]
    for sid in ("S1", "S2"):
        for b in bloki:
            hs.add(h(izm(d, sid, blok=b)))
        for v in ves:
            hs.add(h(izm(d, sid, ves=v)))
    assert len(hs) == 1 + 2 * (len(bloki) + len(ves))


def test_znachenie_vhodit_v_opisanie_bez_nulej_drugih_poley():
    d = karta()
    s = json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, blok={"otbor_po_itogu": {"min_sdelok": 2}}))), sort_keys=True)
    assert '"otbor_po_itogu": {"min_sdelok": 2}' in s and "pauza_bumagi" not in s and "po_sigme" not in s
    s = json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, blok={"pauza_bumagi": 5}))), sort_keys=True)
    assert '"pauza_bumagi": 5' in s and "otbor_po_itogu" not in s
    s = json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, ves={"mnozhitel": 2.5, "po_sigme": PO}))), sort_keys=True)
    assert '"po_sigme": {"okno": 20, "predel": 1.3, "znak": "obratno"}' in s and "posle" not in s and "otbor_po_itogu" not in s


def test_opisanie_polej_polnoe_i_v_dokumente_k57():
    tekst = (DOC / "DVIZHOK.md").read_text(encoding="utf-8")
    puti = [p for p, _ in variant.opisanie_poley() if p.startswith(("ves.po_sigme", "razryv_otkr.otbor_po_itogu", "razryv_otkr.pauza_bumagi"))]
    assert len(puti) == 5 and all(p in tekst for p in puti) and "Дополнение K57" in tekst
