"""K38: хэши прежних вариантов не меняются: хэш каждого варианта кругов 1–24 равен записанному в таблице круга (`KRUG_<N>.csv`); новые поля `razryv_otkr.otn_10`, `otbor.oborot` в хэш входят при значении
и не входят при `null` / отсутствии ключа."""
import dataclasses
import json
from pathlib import Path

import pandas as pd

import kontr_pr_k28 as K
from moex_volatility.kontr.pravila import krug, variant

DOC = Path(krug.VARIANTY).parent
NET = {"srednyaya": {"tip": "net"}}
OB = {"okno": 60, "n": 3, "storona": "verh"}


def test_hesh_variantov_kartochek_1_24_raven_zapisannomu_v_tablicah():
    vsego = 0
    for n in range(1, 25):
        kart = json.loads((Path(krug.VARIANTY) / f"KARTOCHKA_{n}.json").read_text(encoding="utf-8"))
        zapisano = pd.read_csv(DOC / f"KRUG_{n}.csv").groupby("variant")["hesh_varianta"].agg(lambda s: set(s))
        for i in kart["varianty"]:
            if "sborka" in json.loads((Path(krug.VARIANTY) / f"{i}.json").read_text(encoding="utf-8")):
                continue
            v = variant.zagruzit(Path(krug.VARIANTY) / f"{i}.json")
            if "opredelenie" in kart:
                v = dataclasses.replace(v, dividendy=True)
            assert zapisano[i] == {variant.hesh(v)[:16]}, (n, i)
            vsego += 1
    assert vsego >= 400


def dnevnoj(**kw):
    return {"vhod": {"okno": 20, "porog": 2.0}, "vyhod": {**NET, "max_bar": 5}, **kw}


def hesh(s):
    return variant.hesh(variant.iz_slovarya({"id": "t", "S1": s, "S2": s}))


def test_oborot_null_ne_menyaet_hesh_znachenie_menyaet():
    bez = hesh(dnevnoj())
    assert hesh(dnevnoj(otbor={"oborot": None})) == bez and hesh(dnevnoj(otbor={"n_sil": None, "oborot": None})) == bez
    znach = [hesh(dnevnoj(otbor={"oborot": {**OB, **izm}})) for izm in ({}, {"okno": 120}, {"n": 4}, {"storona": "niz"})]
    assert len({bez, *znach}) == 5
    d = variant._bez_novyh_umolchanij(variant.v_slovar(variant.iz_slovarya({"id": "t", "S1": dnevnoj(), "S2": dnevnoj()})))
    assert "oborot" not in d["S1"]["otbor"] and "oborot" not in d["S2"]["otbor"] and "otn_10" not in json.dumps(d)         # (`obem.oborot` — прежнее поле другого блока)


def test_otn_10_null_ne_menyaet_hesh_znachenie_menyaet():
    def h(**pole):
        s = lambda sila: K.pravila_d("razryv_otkr", {**K.ro(sila, 5, 1.5, cel=0.5), **pole})
        return variant.hesh(variant.iz_slovarya({"id": "t", "S1": s("z"), "S2": s("polosa_razryva"), "den": "osnovnaya"}))
    assert h() == h(otn_10=None) != h(otn_10=True) != h(otnositelno_indeksa=True)
