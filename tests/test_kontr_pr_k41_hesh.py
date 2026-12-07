"""K41: хэши прежних вариантов не меняются: хэш каждого варианта кругов 1–26 равен записанному в таблице круга (`KRUG_<N>.csv`); новые поля `razryv_otkr.vnutri`, `maks_pozicij` в хэш входят при значении
и не входят при `null` / отсутствии ключа; описание полей полное (`variant.opisanie_poley`)."""
import dataclasses
import json
from pathlib import Path

import pandas as pd

import kontr_pr_k28 as K
import kontr_pr_k41 as T
from moex_volatility.kontr.pravila import krug, variant

DOC = Path(krug.VARIANTY).parent


def test_hesh_variantov_kartochek_1_26_raven_zapisannomu_v_tablicah():
    vsego = 0
    for n in range(1, 27):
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
    assert vsego >= 420


def hesh_d(**kw):
    """Хэш дневного варианта (S1 — z цены, окно 20, порог 2,0) с полями kw набора правил S1."""
    vyh = {"srednyaya": {"tip": "net"}, "max_bar": 5}
    return variant.hesh(variant.iz_slovarya({"id": "t", "S1": {"vhod": {"okno": 20, "porog": 2.0}, "vyhod": vyh, **kw}, "S2": {"vhod": {"okno": 20, "porog": 2.0}, "vyhod": vyh}}))


def hesh_v(**kw):
    a = K.pravila_d("razryv_otkr", K.ro("z", 20, 1.5, 0.5))
    b = K.pravila_d("razryv_otkr", {**K.ro("polosa", 20, 2.0, 0.5), **kw})
    return variant.hesh(variant.iz_slovarya({"id": "t", "S1": a, "S2": b, "den": "osnovnaya"}))


def test_maks_pozicij_null_ne_menyaet_hesh_znachenie_menyaet():
    bez = hesh_d()
    assert hesh_d(maks_pozicij=None) == bez
    znach = [hesh_d(maks_pozicij=m) for m in (1, 3, 5, 8)]
    assert len({bez, *znach}) == 5
    assert hesh_d(maks_pozicij=3, ves={"mnozhitel": 3.4}) != hesh_d(maks_pozicij=3)
    s = json.dumps(variant._bez_novyh_umolchanij(variant.v_slovar(T.pravila_variant(None))))
    assert "maks_pozicij" not in s


def test_vnutri_null_ne_menyaet_hesh_znachenie_menyaet():
    bez = hesh_v()
    assert hesh_v(vnutri=None) == bez
    znach = [hesh_v(vnutri=x) for x in (0.0, 0.5, 1.0, 1.5)]
    assert len({bez, *znach}) == 5
    assert hesh_v(sila="polosa_10m", okno=39) != bez


def test_opisanie_poley_polnoe():
    polya = dict(variant.opisanie_poley())
    assert {"maks_pozicij", "razryv_otkr.vnutri", "razryv_otkr.sila", "ves.mnozhitel"} <= set(polya) and all(polya.values())
    tekst = (DOC / "DVIZHOK.md").read_text(encoding="utf-8")
    assert "`maks_pozicij`" in tekst and "`razryv_otkr.vnutri`" in tekst and "`polosa_10m`" in tekst
