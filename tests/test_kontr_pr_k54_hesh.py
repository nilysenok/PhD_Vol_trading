"""K54: хэши вариантов кругов 1–36 равны записанным в таблицах; `razryv_otkr.porog_likvid` и блоки `polosa_chas`, `polosa_den` входят в хэш при значении и не входят при `null` (отсутствии); хэш файла фактов запрета коротких — только при `zapret_korotkih = true` в блоке."""
import copy
import dataclasses
import json
from pathlib import Path

import pandas as pd
import pytest

import kontr_pr_k54 as T
from moex_volatility.kontr.pravila import krug, variant, zapret_korotkih as zk

VAR = Path(krug.VARIANTY)
DOC = VAR.parent
LIKV = {"okno": 60, "luchshie": 8, "dlinnye": 1.5, "korotkie": 1.5}


def karta(imya="AL01"):
    return json.loads((VAR / f"{imya}.json").read_text(encoding="utf-8"))


def h(d):
    return variant.hesh(variant.iz_slovarya(d))


def izm(d, sid="S1", **blok):
    d = copy.deepcopy(d)
    d[sid]["razryv_otkr"].update(blok)
    return d


def test_hesh_variantov_kartochek_1_36_raven_zapisannomu_v_tablicah():
    vsego = 0
    for n in range(1, 37):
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
    assert vsego >= 520


def test_porog_likvid_null_ne_vhodit_v_hesh_znachenie_vhodit():
    d = karta("AL01")
    d = izm(izm(d, porog_storon={"dlinnye": 2.5, "korotkie": 2.0}), "S2", porog_storon={"dlinnye": 2.5, "korotkie": 2.0})
    assert h(d) == h(izm(d, porog_likvid=None)) == h(izm(izm(d, porog_likvid=None), "S2", porog_likvid=None))
    assert "porog_likvid" not in json.dumps(variant.v_slovar(variant.iz_slovarya(izm(d, porog_likvid=None))))
    h1, h2 = h(izm(d, porog_likvid=LIKV)), h(izm(d, porog_likvid={**LIKV, "luchshie": 7}))
    assert len({h(d), h1, h2, h(izm(d, "S2", porog_likvid=LIKV))}) == 4


@pytest.mark.parametrize("pole,znach", [("okno", 30), ("luchshie", 9), ("dlinnye", 1.25), ("korotkie", 1.75)])
def test_kazhdoe_pole_porog_likvid_vhodit_v_hesh(pole, znach):
    d = izm(izm(karta("AL01"), porog_storon={"dlinnye": 2.5, "korotkie": 2.0}), "S2", porog_storon={"dlinnye": 2.5, "korotkie": 2.0})
    assert h(izm(d, porog_likvid=LIKV)) != h(izm(d, porog_likvid={**LIKV, pole: znach}))


def chas(**kw):
    return T.variant_("polosa_chas", {**T.blok_chas(maks=2), **kw})


def den(**kw):
    return T.variant_("polosa_den", {**T.blok_den(cel=0.5, maks=2), **kw})


@pytest.mark.parametrize("fn,pole,znach", [(chas, "okno", 6), (chas, "cel", 0.4), (chas, "s", "11:00"), (chas, "po", "17:00"), (chas, "maks_signalov", 3), (chas, "porog_storon", T.porog(3.0)), (chas, "zapret_korotkih", True),
                                           (den, "okno", 6), (den, "dnej", 6), (den, "cel", 0.4), (den, "maks_signalov", 3), (den, "porog_storon", T.porog(3.0)), (den, "zapret_korotkih", True)])
def test_pole_bloka_vhodit_v_hesh(fn, pole, znach):
    assert variant.hesh(fn()) != variant.hesh(fn(**{pole: znach}))


def test_blok_null_ne_vhodit_v_opisanie_variantov_s_drugim_blokom():
    s = json.dumps(variant.v_slovar(chas()))
    assert "polosa_chas" in s and "polosa_den" not in s and "porog_likvid" not in s and "razryv_otkr" not in s
    assert "polosa_chas" not in json.dumps(variant.v_slovar(den()))


def test_hesh_fajla_zapreta_tolko_pri_zapret_korotkih_v_bloke(monkeypatch):
    for fn in (chas, den):
        s_zapretom, bez = fn(zapret_korotkih=True), fn(zapret_korotkih=None)
        a, b = variant.hesh(s_zapretom), variant.hesh(bez)
        monkeypatch.setattr(zk, "hesh_fajla", lambda: "drugoj")
        assert variant.hesh(s_zapretom) != a and variant.hesh(bez) == b
        monkeypatch.undo()
