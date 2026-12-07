"""K37: хэши прежних вариантов не меняются: хэш каждого варианта кругов 1–23 равен записанному в таблице круга (`KRUG_<N>.csv`, посчитан до K37); новые поля `razryv_otkr.maks_signalov`,
`razryv_otkr.otnositelno_indeksa`, `vhod_limit`, `dop.sobytie` в хэш входят при значении и не входят при `null` / отсутствии ключа."""
import dataclasses
import json
from pathlib import Path

import pandas as pd

import kontr_pr_k28 as K
from moex_volatility.kontr.pravila import krug, variant

DOC = Path(krug.VARIANTY).parent
NET = {"srednyaya": {"tip": "net"}}


def test_hesh_variantov_kartochek_1_23_raven_zapisannomu_v_tablicah():
    vsego = 0
    for n in range(1, 24):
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
    assert vsego >= 390


def dnevnoj(dop=None, **kw):
    return {"vhod": {"okno": 20, "porog": 2.0}, "vyhod": {**NET, "max_bar": 5}, **({"dop": dop} if dop else {}), **kw}


def hesh(s, s2=None):
    return variant.hesh(variant.iz_slovarya({"id": "t", "S1": s, "S2": s2 or s}))


def test_vhod_limit_i_dop_sobytie_null_ne_menyayut_hesh_znachenie_menyaet():
    bez = hesh(dnevnoj())
    assert hesh(dnevnoj(vhod_limit=None)) == bez and hesh(dnevnoj({"sobytie": None})) == bez and hesh(dnevnoj({"sobytie": None, "ibs": None}, vhod_limit=None)) == bez
    znach = [hesh(dnevnoj(vhod_limit={"x": 0.5, "dnej": 1})), hesh(dnevnoj(vhod_limit={"x": 1.0, "dnej": 1})), hesh(dnevnoj(vhod_limit={"x": 0.5, "dnej": 2})),
             hesh(dnevnoj({"sobytie": {"do": 3, "posle": 3}})), hesh(dnevnoj({"sobytie": {"do": 5, "posle": 10}})), hesh(dnevnoj({"sobytie": {"do": 3, "posle": 10}})),
             hesh(dnevnoj({"sobytie": {"do": 5, "posle": 10}}, vhod_limit={"x": 0.5, "dnej": 1}))]
    assert len({bez, *znach}) == 8
    d = variant.v_slovar(variant.iz_slovarya({"id": "t", "S1": dnevnoj(), "S2": dnevnoj()}))
    s = json.dumps(variant._bez_novyh_umolchanij(d))
    assert "vhod_limit" not in s and "sobytie" not in s


def test_maks_signalov_i_otnositelno_indeksa_null_ne_menyayut_hesh_znachenie_menyaet():
    def kart(**kw):
        a = K.pravila_d("razryv_otkr", {**K.ro("z", 20, 1.5, 0.5), **kw})
        b = K.pravila_d("razryv_otkr", {**K.ro("polosa_razryva", 60, 4.0, 0.5), **kw})
        return variant.hesh(variant.iz_slovarya({"id": "t", "S1": a, "S2": b, "den": "osnovnaya"}))
    bez = kart()
    assert kart(maks_signalov=None) == bez and kart(otnositelno_indeksa=None) == bez and kart(maks_signalov=None, otnositelno_indeksa=None, maks=None, stop=None) == bez
    znach = [kart(maks_signalov=1), kart(maks_signalov=3), kart(otnositelno_indeksa=True), kart(maks_signalov=3, otnositelno_indeksa=True)]
    assert len({bez, *znach}) == 5
    d = K.pravila_d("razryv_otkr", K.ro("z", 20, 1.5, 0.5))
    s = json.dumps(variant._bez_novyh_umolchanij(variant.v_slovar(variant.iz_slovarya({"id": "t", "S1": d, "S2": K.pravila_d("razryv_otkr", K.ro("polosa", 20, 1.5, 0.5)), "den": "osnovnaya"}))))
    assert "maks_signalov" not in s and "otnositelno_indeksa" not in s
