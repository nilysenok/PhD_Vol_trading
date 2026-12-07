"""K39: хэши прежних вариантов не меняются: хэш каждого варианта кругов 1–25 равен записанному в таблице круга (`KRUG_<N>.csv`); новые поля `ves.mnozhitel`, `impuls.maks_signalov`
в хэш входят при значении и не входят при `null` / отсутствии ключа; описание полей полное (`variant.opisanie_poley`)."""
import dataclasses
import json
from pathlib import Path

import pandas as pd

import kontr_pr_k28 as K
import kontr_pr_k35 as I
from moex_volatility.kontr.pravila import krug, variant

DOC = Path(krug.VARIANTY).parent


def test_hesh_variantov_kartochek_1_25_raven_zapisannomu_v_tablicah():
    vsego = 0
    for n in range(1, 26):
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
    assert vsego >= 410


def hesh_ro(ves=None, **kw):
    a = K.pravila_d("razryv_otkr", {**K.ro("z", 20, 1.5, 0.5), "maks_signalov": 5, **kw}, **({"ves": ves} if ves is not None else {}))
    b = K.pravila_d("razryv_otkr", {**K.ro("polosa_razryva", 60, 4.0, 0.5), "maks_signalov": 5, **kw}, **({"ves": ves} if ves is not None else {}))
    return variant.hesh(variant.iz_slovarya({"id": "t", "S1": a, "S2": b, "den": "osnovnaya"}))


def hesh_i(m=None, **kw):
    b = {} if m is None else {"maks_signalov": m}
    s1, s2 = K.pravila_d("impuls", {**I.ip_("z"), **b}, **kw), K.pravila_d("impuls", {**I.ip_("polosa"), **b}, **kw)
    return variant.hesh(variant.iz_slovarya({"id": "t", "S1": s1, "S2": s2, "den": "osnovnaya"}))


def test_ves_null_ne_menyaet_hesh_znachenie_menyaet():
    bez = hesh_ro()
    assert hesh_ro(ves=None) == bez
    znach = [hesh_ro(ves={"mnozhitel": 2.0}), hesh_ro(ves={"mnozhitel": 3.0}), hesh_ro(ves={"mnozhitel": 3.4})]
    assert len({bez, *znach}) == 4
    s = json.dumps(variant._bez_novyh_umolchanij(variant.v_slovar(variant.iz_slovarya({"id": "t", "den": "osnovnaya",
        "S1": K.pravila_d("razryv_otkr", K.ro("z", 20, 1.5, 0.5), ves=None), "S2": K.pravila_d("razryv_otkr", K.ro("polosa", 20, 1.5, 0.5), ves=None)}))))
    assert "ves" not in s and "mnozhitel" not in s


def test_impuls_maks_signalov_null_ne_menyaet_hesh_znachenie_menyaet():
    bez = hesh_i()
    assert hesh_i(None) == bez
    znach = [hesh_i(1), hesh_i(3), hesh_i(5)]
    assert len({bez, *znach}) == 4
    a = K.pravila_d("impuls", {**I.ip_("z"), "maks_signalov": None})
    s = json.dumps(variant._bez_novyh_umolchanij(variant.v_slovar(variant.iz_slovarya({"id": "t", "S1": a, "S2": K.pravila_d("impuls", I.ip_("polosa")), "den": "osnovnaya"}))))
    assert "maks_signalov" not in s


def test_opisanie_poley_polnoe():
    polya = dict(variant.opisanie_poley())
    assert "ves.mnozhitel" in polya and "impuls.maks_signalov" in polya and all(polya.values())
    tekst = (DOC / "DVIZHOK.md").read_text(encoding="utf-8")
    assert "`ves.mnozhitel`" in tekst and "`impuls.maks_signalov`" in tekst
