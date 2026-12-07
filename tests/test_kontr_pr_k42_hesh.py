"""K42: хэши прежних вариантов не меняются: хэш каждого варианта кругов 1–27 равен записанному в таблице круга (`KRUG_<N>.csv`); новое поле `razryv_otkr.podtverzhdenie` в хэш входит при значении
и не входит при `null` / отсутствии ключа; `sila = polosa_doh` меняет хэш; описание полей полное (`variant.opisanie_poley`)."""
import dataclasses
import json
from pathlib import Path

import pandas as pd

import kontr_pr_k28 as K
from moex_volatility.kontr.pravila import krug, variant

DOC = Path(krug.VARIANTY).parent


def test_hesh_variantov_kartochek_1_27_raven_zapisannomu_v_tablicah():
    vsego = 0
    for n in range(1, 28):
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
    assert vsego >= 430


def hesh_v(**kw):
    a = K.pravila_d("razryv_otkr", K.ro("z", 20, 1.5, 0.5))
    b = K.pravila_d("razryv_otkr", {**K.ro("polosa_razryva", 20, 2.0, 0.5), **kw})
    return variant.hesh(variant.iz_slovarya({"id": "t", "S1": a, "S2": b, "den": "osnovnaya"}))


def test_podtverzhdenie_null_ne_menyaet_hesh_znachenie_menyaet():
    bez = hesh_v()
    assert hesh_v(podtverzhdenie=None) == bez
    assert hesh_v(podtverzhdenie=True) != bez
    v = variant.iz_slovarya({"id": "t", "S1": K.pravila_d("razryv_otkr", K.ro("z", 20, 1.5, 0.5)), "S2": K.pravila_d("razryv_otkr", K.ro("polosa_razryva", 20, 2.0, 0.5)), "den": "osnovnaya"})
    assert "podtverzhdenie" not in json.dumps(variant._bez_novyh_umolchanij(variant.v_slovar(v)))


def test_polosa_doh_menyaet_hesh():
    assert hesh_v(sila="polosa_doh") != hesh_v() != hesh_v(podtverzhdenie=True)


def test_opisanie_poley_polnoe():
    polya = dict(variant.opisanie_poley())
    assert {"razryv_otkr.podtverzhdenie", "razryv_otkr.sila"} <= set(polya) and all(polya.values())
    assert "polosa_doh" in polya["razryv_otkr.sila"]
