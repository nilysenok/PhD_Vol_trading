"""K53: хэши вариантов кругов 1–35 равны записанным в таблицах; новые поля `razryv_otkr.dolya_oborota`, `za_diapazon`, `sila` = atr | z_mad | polosa_mad и `ili.porog_storon` входят в хэш при значении и не входят при `null`."""
import copy
import dataclasses
import json
from pathlib import Path

import pandas as pd
import pytest

from moex_volatility.kontr.pravila import krug, variant

VAR = Path(krug.VARIANTY)
DOC = VAR.parent
PS = {"dlinnye": 2.5, "korotkie": 2.0}


def karta(imya="AL01"):
    return json.loads((VAR / f"{imya}.json").read_text(encoding="utf-8"))


def izm(d, sid="S1", blok=None, ili=None):
    d = copy.deepcopy(d)
    d[sid]["razryv_otkr"].update(blok or {})
    if ili is not None:
        d[sid]["razryv_otkr"]["ili"].update(ili)
    return d


def h(d):
    return variant.hesh(variant.iz_slovarya(d))


def test_hesh_variantov_kartochek_1_35_raven_zapisannomu_v_tablicah():
    vsego = 0
    for n in range(1, 36):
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


@pytest.mark.parametrize("pole", ["dolya_oborota", "za_diapazon"])
def test_null_polya_ne_vhodit_v_hesh(pole):
    d = karta()
    assert h(d) == h(izm(d, blok={pole: None})) == h(izm(d, "S2", blok={pole: None}))
    assert pole not in json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, blok={pole: None}))))


def test_ili_porog_storon_null_ne_vhodit_v_hesh_i_v_opisanie():
    d = karta()
    assert "ili" in d["S1"]["razryv_otkr"] and h(d) == h(izm(d, ili={"porog_storon": None}))
    assert "porog_storon" not in json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, ili={"porog_storon": None})))["S1"]["razryv_otkr"]["ili"])


def test_vse_novye_null_odnovremenno_ne_menyayut_hesh():
    d = karta()
    assert h(d) == h(izm(d, blok={"dolya_oborota": None, "za_diapazon": None}, ili={"porog_storon": None}))


def test_znacheniya_vhodyat_v_hesh_i_razlichayutsya():
    d = karta()
    hs = {h(d)}
    znach = [{"dolya_oborota": {"kapital_mln": 10, "dolya": 0.25}}, {"dolya_oborota": {"kapital_mln": 10, "dolya": 0.10}}, {"dolya_oborota": {"kapital_mln": 100, "dolya": 0.25}},
             {"za_diapazon": "obe"}, {"za_diapazon": "dlinnye"}]
    for blok in znach:
        for sid in ("S1", "S2"):
            hs.add(h(izm(d, sid, blok=blok)))
    hs.add(h(izm(d, ili={"porog_storon": PS})))
    hs.add(h(izm(d, ili={"porog_storon": {"dlinnye": 3.0, "korotkie": 2.0}})))
    for sila, sid in (("atr", "S1"), ("z_mad", "S1"), ("polosa_mad", "S2")):
        hs.add(h(izm(d, sid, blok={"sila": sila})))
    assert len(hs) == 1 + 2 * len(znach) + 2 + 3


def test_znachenie_vhodit_v_opisanie_bez_nulej_drugih_poley():
    d = karta()
    s = json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, blok={"za_diapazon": "dlinnye"}))), sort_keys=True)
    assert '"za_diapazon": "dlinnye"' in s and "dolya_oborota" not in s
    s = json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, blok={"dolya_oborota": {"kapital_mln": 10, "dolya": 0.25}}))), sort_keys=True)
    assert '"dolya_oborota": {"dolya": 0.25, "kapital_mln": 10.0}' in s and "za_diapazon" not in s
