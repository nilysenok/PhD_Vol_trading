"""K48: хэши прежних вариантов не меняются (кругов 1–31); новые поля `razryv_otkr.zapret_korotkih`, `porog_storon`, `filtr_dlinnyh`, `sila = diapazon` в хэш входят при значении и не входят при `null`;
хэш файла фактов — только при `zapret_korotkih = true`; ошибки загрузки и совместимость (с `ili`, `ves`, `napravleniya`, `pereryv`, `bez_otsechki`, друг с другом — можно; `podtverzhdenie`, `stop`, `otn_10`,
`obem_otkr`, `vchera_*`, `limit` — ошибка; `diapazon` — только S1 и без `ili`)."""
import copy
import dataclasses
import json
from pathlib import Path

import pandas as pd
import pytest

from moex_volatility.kontr.pravila import krug, variant, zapret_korotkih as zk

VAR = Path(krug.VARIANTY)
DOC = VAR.parent
ZAP = {"zapret_korotkih": True}
PS = {"porog_storon": {"dlinnye": 2.5, "korotkie": 1.5}}
FD = {"filtr_dlinnyh": {"vid": "trend", "okno": 200}}
DIAP = {"sila": "diapazon", "okno": 20, "porog": 1.0}


def karta(imya="AF05"):
    return json.loads((VAR / f"{imya}.json").read_text(encoding="utf-8"))


def izm(d, sid="S1", blok=None, **verh):
    d = copy.deepcopy(d)
    d[sid]["razryv_otkr"].update(blok or {})
    d[sid].update(verh)
    return d


def oshibka(d, tekst):
    with pytest.raises(variant.VariantOshibka, match=tekst):
        variant.iz_slovarya(d)


def test_hesh_variantov_kartochek_1_31_raven_zapisannomu_v_tablicah():
    vsego = 0
    for n in range(1, 32):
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
    assert vsego >= 480


@pytest.mark.parametrize("pole,znach", [("zapret_korotkih", None), ("porog_storon", None), ("filtr_dlinnyh", None)])
def test_null_ne_vhodit_v_hesh(pole, znach):
    d = karta()
    a = variant.hesh(variant.iz_slovarya(d))
    b = variant.hesh(variant.iz_slovarya(izm(d, blok={pole: znach})))
    c = variant.hesh(variant.iz_slovarya(izm(d, "S2", blok={pole: znach})))
    assert a == b == c
    assert pole not in json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, blok={pole: znach}))))


def test_znacheniya_vhodyat_v_hesh_i_razlichayutsya():
    d = karta()
    hs = {variant.hesh(variant.iz_slovarya(izm(d)))}
    for blok in (ZAP, PS, FD, {"porog_storon": {"dlinnye": 2.5, "korotkie": 2.0}}, {"filtr_dlinnyh": {"vid": "rynok", "okno": 200}}, {"filtr_dlinnyh": {"vid": "trend", "okno": 100}}, {**ZAP, **PS}):
        for sid in ("S1", "S2"):
            hs.add(variant.hesh(variant.iz_slovarya(izm(d, sid, blok=blok))))
    assert len(hs) == 1 + 7 * 2
    hs = {variant.hesh(variant.iz_slovarya(izm(d, blok={"sila": "diapazon", "okno": o, "porog": p, "ili": None}))) for o, p in ((20, 1.0), (20, 0.0), (60, 1.0), (10, 1.5))}
    assert len(hs) == 4


def test_hesh_faila_faktov_tolko_pri_zapret_korotkih_true(tmp_path, monkeypatch):
    d = karta()
    chistaya = variant.hesh(variant.iz_slovarya(d))
    s_zapretom = variant.hesh(variant.iz_slovarya(izm(d, blok=ZAP)))
    s_zapretom_s2 = variant.hesh(variant.iz_slovarya(izm(d, "S2", blok=ZAP)))
    f = tmp_path / "z.csv"
    f.write_text(Path(zk.FAJL).read_text(encoding="utf-8") + "2023-01-01,2023-01-02,x,y\n", encoding="utf-8")
    monkeypatch.setattr(zk, "FAJL", f)
    assert variant.hesh(variant.iz_slovarya(d)) == chistaya                                    # null: файл в хэш не входит
    assert variant.hesh(variant.iz_slovarya(izm(d, blok={"zapret_korotkih": None}))) == chistaya
    assert variant.hesh(variant.iz_slovarya(izm(d, blok=ZAP))) != s_zapretom                   # true: изменился файл — изменился хэш
    assert variant.hesh(variant.iz_slovarya(izm(d, "S2", blok=ZAP))) != s_zapretom_s2


def test_zapret_korotkih_hesh_faila_ravno_sha256_soderzhimogo():
    import hashlib
    assert zk.hesh_fajla() == hashlib.sha256(Path(zk.FAJL).read_bytes()).hexdigest()


def test_vse_polya_sovmestimy_s_ili_ves_napravleniyami_i_mezhdu_soboj():
    d = karta("AH09")
    for sid in ("S1", "S2"):
        d[sid]["ves"] = {"mnozhitel": 1.6}
        d[sid]["razryv_otkr"].update({**ZAP, **PS, **FD, "pereryv": "bez", "bez_otsechki": True})
    for n in ("obe", "dlinnye", "korotkie"):
        d["S1"]["napravleniya"] = n
        v = variant.iz_slovarya(d)
        assert v.S1.razryv_otkr.ili is not None and v.S2.razryv_otkr.porog_storon.korotkie == 1.5 and v.S1.razryv_otkr.filtr_dlinnyh.vid == "trend" and v.S2.razryv_otkr.zapret_korotkih is True


def test_diapazon_sovmestim_s_maks_signalov_cel_ves():
    d = izm(karta("AH09"), blok={**DIAP, "ili": None, "cel": 0.5, "maks_signalov": 5}, ves={"mnozhitel": 1.7})
    v = variant.iz_slovarya(d)
    assert v.S1.razryv_otkr.sila == "diapazon" and v.S1.ves.mnozhitel == 1.7
    assert variant.iz_slovarya(izm(karta(), blok={**DIAP, "porog": 0.0})).S1.razryv_otkr.porog == 0.0


NESOV = [{"podtverzhdenie": True}, {"otn_10": True}, {"obem_otkr": {"okno": 20, "maks": 1.5}}, {"vchera": "po"}, {"vchera_sigma": {"maks": 1.0}}, {"limit": {"dolya": 0.25, "srok": None}}]


@pytest.mark.parametrize("pole", [ZAP, PS, FD])
def test_stop_sovmestim_zagruzhaetsya_i_hesh_otlichaetsya(pole):
    """K63: `stop` с `zapret_korotkih`, `porog_storon`, `filtr_dlinnyh` больше не ошибка; хэш отличается от варианта без `stop`."""
    bez = variant.hesh(variant.iz_slovarya(izm(karta(), blok=pole)))
    so_stopom = variant.hesh(variant.iz_slovarya(izm(karta(), blok={**pole, "stop": 1.0})))
    assert so_stopom != bez


@pytest.mark.parametrize("pole", [ZAP, PS, FD])
@pytest.mark.parametrize("nesov", NESOV)
def test_nesovmestimye_polya_oshibka_zagruzki(pole, nesov):
    oshibka(izm(karta(), blok={**pole, **nesov}), "razryv_otkr")


@pytest.mark.parametrize("pole", [ZAP, PS, FD])
def test_sila_vchera_i_ne_z_polosa_doh_oshibka(pole):
    oshibka(izm(karta(), blok={"sila": "vchera_z", **pole}), "razryv_otkr")
    oshibka(izm(karta(), "S2", blok={"sila": "polosa", **pole}), "razryv_otkr")
    oshibka(izm(karta(), "S2", blok={"sila": "vchera_polosa", **pole}), "razryv_otkr")


@pytest.mark.parametrize("blok,tekst", [({"zapret_korotkih": False}, "zapret_korotkih"), ({"porog_storon": {"dlinnye": 0.0, "korotkie": 1.5}}, "porog_storon"), ({"porog_storon": {"dlinnye": 2.0, "korotkie": -1.0}}, "porog_storon"),
                                         ({"porog_storon": {"dlinnye": 2.0}}, "korotkie|porog_storon|argument"), ({"porog_storon": {"dlinnye": 2.0, "korotkie": 1.5, "x": 1}}, "неизвестные"), ({"porog_storon": 2.0}, "ожидался объект"),
                                         ({"filtr_dlinnyh": {"vid": "tren", "okno": 200}}, "vid"), ({"filtr_dlinnyh": {"vid": "trend", "okno": 4}}, "okno"), ({"filtr_dlinnyh": {"vid": "trend", "okno": 251}}, "okno"),
                                         ({"filtr_dlinnyh": {"vid": "trend", "okno": 20.5}}, "okno|целое"), ({"porog_storon": {"dlinnye": 2.0, "korotkie": 1.5}, "maks": 3.0}, "maks")])
def test_znacheniya_vne_dopuska(blok, tekst):
    oshibka(izm(karta(), blok=blok), tekst)


@pytest.mark.parametrize("blok", [{"ili": {"sila": "polosa_doh", "okno": 20, "porog": 2.0}}, {"maks": 3.0}, {"stop": 1.0}, {"otn_10": True}, {"otnositelno_indeksa": True}, {"vnutri": 1.0}, {"podtverzhdenie": True},
                                  {"obem_otkr": {"okno": 20, "maks": 1.5}}, {"vchera": "po"}, {"vchera_sigma": {"maks": 1.0}}, {"limit": {"dolya": 0.25, "srok": None}}, {"pereryv": "bez"}, {"bez_otsechki": True},
                                  PS, FD, ZAP])
def test_diapazon_nesovmestim_oshibka(blok):
    oshibka(izm(karta(), blok={**DIAP, **blok}), "razryv_otkr")


def test_diapazon_tolko_u_S1():
    oshibka(izm(karta(), "S2", blok=DIAP), "sila")
    oshibka(izm(karta(), blok={**DIAP, "porog": -1.0}), "porog")
    oshibka(izm(karta(), blok={**DIAP, "okno": 4}), "okno")
    oshibka(izm(karta(), blok={"porog": 0.0}), "porog")                                         # у `z` порог 0 — по-прежнему ошибка
