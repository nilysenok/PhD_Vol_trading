"""K50: хэши вариантов кругов 1–33 равны записанным в таблицах; новые поля `razryv_otkr.maks_signalov_storony`, `cel_storon`, `povtor` в хэш входят при значении и не входят при `null`."""
import copy
import dataclasses
import json
from pathlib import Path

import pandas as pd
import pytest

from moex_volatility.kontr.pravila import krug, variant

VAR = Path(krug.VARIANTY)
DOC = VAR.parent
NOVYE = ("maks_signalov_storony", "cel_storon", "povtor")


def karta(imya="AJ01"):
    return json.loads((VAR / f"{imya}.json").read_text(encoding="utf-8"))


def izm(d, sid="S1", blok=None):
    d = copy.deepcopy(d)
    d[sid]["razryv_otkr"].update(blok or {})
    return d


def h(d):
    return variant.hesh(variant.iz_slovarya(d))


def test_hesh_variantov_kartochek_1_33_raven_zapisannomu_v_tablicah():
    vsego = 0
    for n in range(1, 34):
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


def test_vse_tri_null_odnovremenno_ne_menyayut_hesh():
    d = karta()
    assert h(d) == h(izm(d, blok={k: None for k in NOVYE}))


def test_znacheniya_vhodyat_v_hesh_i_razlichayutsya():
    d = karta()
    hs = {h(d)}
    znach = [{"maks_signalov": None, "maks_signalov_storony": 2}, {"maks_signalov": None, "maks_signalov_storony": 3}, {"cel_storon": {"dlinnye": 0.5, "korotkie": 0.75}},
             {"cel_storon": {"dlinnye": 0.75, "korotkie": 0.5}}, {"cel_storon": {"dlinnye": 0.25, "korotkie": 0.5}}, {"povtor": 1}, {"povtor": 2}]
    for blok in znach:
        for sid in ("S1", "S2"):
            hs.add(h(izm(d, sid, blok=blok)))
    assert len(hs) == 1 + 2 * len(znach)


def test_znachenie_vhodit_v_opisanie_bez_nulej_drugih_poley():
    d = karta()
    s = json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, blok={"cel_storon": {"dlinnye": 0.5, "korotkie": 0.75}}))), sort_keys=True)
    assert '"cel_storon": {"dlinnye": 0.5, "korotkie": 0.75}' in s and "povtor" not in s and "maks_signalov_storony" not in s
