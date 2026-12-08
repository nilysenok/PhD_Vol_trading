"""K47: хэши прежних вариантов не меняются (кругов 1–30); новые поля `razryv_otkr.limit`, `pereryv`, `bez_otsechki` и `napravleniya = korotkie` в хэш входят при значении и не входят при `null` / отсутствии ключа;
ошибки загрузки и совместимость (`ili` с `ves`, `napravleniya`, друг с другом — можно; `podtverzhdenie`, `stop`, `otn_10`, `obem_otkr`, `vchera_*` — ошибка)."""
import copy
import dataclasses
import json
from pathlib import Path

import pandas as pd
import pytest

from moex_volatility.kontr.pravila import krug, variant

VAR = Path(krug.VARIANTY)
DOC = VAR.parent


def karta(imya="AF05"):
    return json.loads((VAR / f"{imya}.json").read_text(encoding="utf-8"))


def izm(d, sid="S1", blok=None, **verh):
    """Копия карточки d: blok — поля блока `razryv_otkr` стратегии sid; verh — поля набора правил."""
    d = copy.deepcopy(d)
    d[sid]["razryv_otkr"].update(blok or {})
    d[sid].update(verh)
    return d


def test_hesh_variantov_kartochek_1_30_raven_zapisannomu_v_tablicah():
    vsego = 0
    for n in range(1, 31):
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
    assert vsego >= 450


def hesh(d):
    return variant.hesh(variant.iz_slovarya(d))


POLYA = [("limit", {"dolya": 0.25, "srok": None}), ("pereryv", "bez"), ("pereryv", "tolko"), ("bez_otsechki", True)]


@pytest.mark.parametrize("pole,znach", POLYA)
def test_novoe_pole_null_ne_menyaet_hesh_znachenie_menyaet(pole, znach):
    d = karta()
    bez = hesh(d)
    assert hesh(izm(d, blok={pole: None})) == bez and hesh(izm(d, "S2", blok={pole: None})) == bez
    assert hesh(izm(d, blok={pole: znach})) != bez and hesh(izm(d, "S2", blok={pole: znach})) != bez
    assert pole not in json.dumps(variant.v_slovar(variant.iz_slovarya(d)))


def test_raznye_znacheniya_dayut_raznye_heshi():
    d = karta()
    hs = {hesh(izm(d, blok={"limit": {"dolya": x, "srok": s}})) for x in (0.1, 0.25, 0.5) for s in (None, 3, 6)}
    hs |= {hesh(izm(d, blok=b)) for b in ({"pereryv": "bez"}, {"pereryv": "tolko"}, {"bez_otsechki": True}, {"pereryv": "bez", "bez_otsechki": True})} | {hesh(izm(d, napravleniya=n)) for n in ("dlinnye", "korotkie")}
    assert len(hs) == 9 + 4 + 2


def test_napravleniya_korotkie_dopustimo_tolko_s_blokom_razryv_otkr():
    d = karta()
    assert variant.iz_slovarya(izm(d, napravleniya="korotkie")).S1.napravleniya == "korotkie"
    bez = copy.deepcopy(d)
    del bez["S1"]["razryv_otkr"]
    bez["S1"].update({"napravleniya": "korotkie", "vhod": {"okno": 20, "porog": 1.5}})
    with pytest.raises(variant.VariantOshibka, match="korotkie"):
        variant.iz_slovarya(bez)
    with pytest.raises(variant.VariantOshibka, match="napravleniya"):
        variant.iz_slovarya(izm(d, napravleniya="drugie"))


def test_ili_vmeste_s_ves_dopustimo_AI01_AI02():
    d = karta("AH09")
    for m1, m2 in ((1.7, 1.6), (2.0, 1.6)):
        a = copy.deepcopy(d)
        a["S1"]["ves"], a["S2"]["ves"] = {"mnozhitel": m1}, {"mnozhitel": m2}
        v = variant.iz_slovarya(a)
        assert v.S1.ves.mnozhitel == m1 and v.S1.razryv_otkr.ili is not None and v.S2.ves.mnozhitel == m2 and v.S2.razryv_otkr.ili.okno == 10
    a = copy.deepcopy(d)
    a["S1"]["ves"] = {"mnozhitel": 3.5}                                                # 3,5 · 5 > 17 — по-прежнему ошибка
    with pytest.raises(variant.VariantOshibka, match="ves"):
        variant.iz_slovarya(a)


def test_vse_tri_sovmestimy_s_ili_ves_napravleniyami_i_mezhdu_soboj():
    d = karta("AH09")
    for sid in ("S1", "S2"):
        d[sid]["ves"] = {"mnozhitel": 1.6}
        d[sid]["razryv_otkr"].update({"limit": {"dolya": 0.25, "srok": 6}, "pereryv": "bez", "bez_otsechki": True})
    for n in ("obe", "dlinnye", "korotkie"):
        d["S1"]["napravleniya"] = n
        v = variant.iz_slovarya(d)
        assert v.S1.razryv_otkr.limit.srok == 6 and v.S2.razryv_otkr.bez_otsechki is True


def oshibka(d, tekst):
    with pytest.raises(variant.VariantOshibka, match=tekst):
        variant.iz_slovarya(d)


@pytest.mark.parametrize("pole", ["limit", "pereryv", "bez_otsechki"])
@pytest.mark.parametrize("nesov", [{"podtverzhdenie": True}, {"stop": 1.0}, {"otn_10": True}, {"obem_otkr": {"okno": 20, "maks": 1.5}}, {"vchera": "po"}, {"vchera_sigma": {"maks": 1.0}}])
def test_nesovmestimye_polya_oshibka_zagruzki(pole, nesov):
    znach = {"limit": {"dolya": 0.25, "srok": None}, "pereryv": "bez", "bez_otsechki": True}[pole]
    oshibka(izm(karta(), blok={pole: znach, **nesov}), "razryv_otkr")


@pytest.mark.parametrize("pole", ["limit", "pereryv", "bez_otsechki"])
def test_sila_vchera_i_ne_z_polosa_doh_oshibka(pole):
    znach = {"limit": {"dolya": 0.25, "srok": None}, "pereryv": "bez", "bez_otsechki": True}[pole]
    oshibka(izm(karta(), blok={"sila": "vchera_z", pole: znach}), "razryv_otkr")
    oshibka(izm(karta(), "S2", blok={"sila": "polosa", pole: znach}), "razryv_otkr")


@pytest.mark.parametrize("limit,tekst", [({"dolya": 0.0, "srok": None}, "dolya"), ({"dolya": -0.1, "srok": None}, "dolya"), ({"dolya": 0.25, "srok": 0}, "srok"),
                                         ({"dolya": 0.25, "srok": 1.5}, "srok|целое"), ({"dolya": "a", "srok": None}, "dolya|число"), ({"dolya": 0.25, "ctok": 3}, "ctok|неизвестные")])
def test_limit_znacheniya_vne_dopuska(limit, tekst):
    oshibka(izm(karta(), blok={"limit": limit}), tekst)


@pytest.mark.parametrize("blok,tekst", [({"pereryv": "nedelya"}, "pereryv"), ({"bez_otsechki": False}, "bez_otsechki"), ({"pereryv": 1}, "pereryv|строка")])
def test_kalendar_znacheniya_vne_dopuska(blok, tekst):
    oshibka(izm(karta(), blok=blok), tekst)


def test_bez_otsechki_trebuet_dividendy():
    d = karta()
    d["dividendy"] = False
    d["S1"]["razryv_otkr"]["bez_otsechki"] = True
    oshibka(d, "dividendy")
    d["dividendy"] = True
    assert variant.iz_slovarya(d).S1.razryv_otkr.bez_otsechki is True
