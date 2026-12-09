"""K46: хэши прежних вариантов не меняются (хэш каждого варианта кругов 1–29 равен записанному в `KRUG_<N>.csv`); `razryv_otkr.ili` при `null` / отсутствии ключа и блок `shok` при `null` в хэш не входят,
при значении входят и меняют хэш; новые значения `sila` (`vchera_z`, `vchera_polosa`) различаются; описание полей полное; ошибки загрузки и совместимость."""
import dataclasses
import json
from pathlib import Path

import pandas as pd
import pytest

import kontr_pr_k28 as K
import kontr_pr_k46 as T
from moex_volatility.kontr.pravila import krug, variant

DOC = Path(krug.VARIANTY).parent
ILI = {"sila": "polosa_doh", "okno": 20, "porog": 2.0}


def test_hesh_variantov_kartochek_1_29_raven_zapisannomu_v_tablicah():
    vsego = 0
    for n in range(1, 30):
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
    assert vsego >= 450


def var(s1=None, s2=None, **kw):
    """Вариант: S1 `z` 20 / 1,5; S2 `polosa_doh` 20 / 2,0 с полями kw; s1 / s2 — свои блоки `razryv_otkr` целиком."""
    a = K.pravila_d("razryv_otkr", s1 or K.ro("z", 20, 1.5, 0.5))
    b = K.pravila_d("razryv_otkr", s2 or {**K.ro("polosa_doh", 20, 2.0, 0.5), **kw})
    return variant.iz_slovarya({"id": "t", "S1": a, "S2": b, "den": "osnovnaya"})


def var_shok(**kw):
    a, b = (K.pravila_d("shok", {**T.blok_shok(x), **kw}) for x in ("z", "polosa"))
    return variant.iz_slovarya({"id": "t", "S1": a, "S2": b, "den": "osnovnaya"})


def test_ili_null_ne_menyaet_hesh_znachenie_menyaet():
    bez = variant.hesh(var())
    assert variant.hesh(var(ili=None)) == bez and variant.hesh(var(ili=ILI)) != bez
    assert "ili" not in json.dumps(variant.v_slovar(var())) and "ili" in json.dumps(variant.v_slovar(var(ili=ILI)))


def test_shok_null_ne_vhodit_v_hesh():
    a = K.pravila_d("razryv_otkr", K.ro("z", 20, 1.5, 0.5))
    a["shok"] = None
    assert variant.hesh(variant.iz_slovarya({"id": "t", "S1": a, "S2": K.pravila_d("razryv_otkr", K.ro("polosa_doh", 20, 2.0, 0.5)), "den": "osnovnaya"})) == variant.hesh(var(s2={**K.ro("polosa_doh", 20, 2.0, 0.5)}))
    assert "shok" not in json.dumps(variant.v_slovar(var()))


def test_raznye_znacheniya_dayut_raznye_heshi():
    heshi = {variant.hesh(var(ili=ILI)), variant.hesh(var(ili={**ILI, "okno": 10})), variant.hesh(var(ili={**ILI, "porog": 2.5})), variant.hesh(var(ili={**ILI, "sila": "z"})),
             variant.hesh(var()),
             variant.hesh(var(s1={"sila": "vchera_z", "okno": 20, "porog": 2.5, "cel": 0.5, "vchera": None})),
             variant.hesh(var(s1={"sila": "vchera_z", "okno": 20, "porog": 2.0, "cel": 0.5})),
             variant.hesh(var_shok()), variant.hesh(var_shok(okno=78)), variant.hesh(var_shok(porog=5.0)), variant.hesh(var_shok(s="10:00")), variant.hesh(var_shok(do="17:00")),
             variant.hesh(var_shok(maks_signalov=3)), variant.hesh(var_shok(cel=0.5)), variant.hesh(var_shok(uderzhanie=18))}
    assert len(heshi) == 15


def test_opisanie_poley_polnoe():
    polya = dict(variant.opisanie_poley())
    nuzhnye = {"razryv_otkr.ili.sila", "razryv_otkr.ili.okno", "razryv_otkr.ili.porog", *(f"shok.{x}" for x in ("sila", "okno", "porog", "s", "do", "maks_signalov", "cel", "uderzhanie"))}
    assert nuzhnye <= set(polya) and all(polya.values()) and "vchera_z" in polya["razryv_otkr.sila"] and "vchera_polosa" in polya["razryv_otkr.sila"]


@pytest.mark.parametrize("kw", [
    {"sila": "polosa"}, {"sila": "z"}, {"okno": 4}, {"okno": 2001}, {"porog": 0.0}, {"porog": float("nan")}, {"s": "11:05"}, {"s": "09:00"}, {"do": "19:00"}, {"s": "12:00", "do": "11:00"},
    {"uderzhanie": 0}, {"uderzhanie": 1.5}, {"maks_signalov": 0}, {"cel": 0.0}, {"cel": 1.5}, {"sila": "vchera_z"},
])
def test_oshibki_shok_zagruzki(kw):
    """Первый набор — S1 (`z`): `sila = polosa` у S1 и `z` у S2 — ошибка; остальное — по полям."""
    a, b = (K.pravila_d("shok", {**T.blok_shok(x), **kw}) for x in ("z", "polosa"))
    if kw.get("sila") == "z":
        b = K.pravila_d("shok", T.blok_shok("z"))
    with pytest.raises(variant.VariantOshibka):
        variant.iz_slovarya({"id": "t", "S1": a, "S2": b, "den": "osnovnaya"})


def test_shok_tolko_s_den_osnovnaya_i_bez_drugih_blokov():
    a, b = (K.pravila_d("shok", T.blok_shok(x)) for x in ("z", "polosa"))
    with pytest.raises(variant.VariantOshibka):
        variant.iz_slovarya({"id": "t", "S1": a, "S2": b, "den": "fajl"})
    a["razryv_otkr"] = K.ro("z", 20, 1.5, 0.5)
    with pytest.raises(variant.VariantOshibka):
        variant.iz_slovarya({"id": "t", "S1": a, "S2": b, "den": "osnovnaya"})


def test_vchera_sila_u_ne_togo_nabora_oshibka():
    with pytest.raises(variant.VariantOshibka):
        var(s2={"sila": "vchera_z", "okno": 20, "porog": 2.0, "cel": 0.5})
    with pytest.raises(variant.VariantOshibka):
        var(s1={"sila": "vchera_polosa", "okno": 20, "porog": 2.0, "cel": 0.5})
    assert var(s1={"sila": "vchera_z", "okno": 20, "porog": 2.0, "cel": 0.5}, s2={"sila": "vchera_polosa", "okno": 20, "porog": 2.0, "cel": 0.5, "maks_signalov": 5})


@pytest.mark.parametrize("kw", [{"maks": 3.0}, {"stop": 1.5}, {"otn_10": True}, {"otnositelno_indeksa": True}, {"podtverzhdenie": True}, {"vchera": "po"}, {"vchera_sigma": {"maks": 1.0}},
                                {"obem_otkr": {"okno": 20, "maks": 1.5}}, {"ili": ILI}])
def test_vchera_sila_nesovmestima_s_lishnimi_polyami(kw):
    with pytest.raises(variant.VariantOshibka):
        var(s1={"sila": "vchera_z", "okno": 20, "porog": 2.0, "cel": 0.5, **kw})


@pytest.mark.parametrize("kw", [
    {"podtverzhdenie": True}, {"otn_10": True}, {"obem_otkr": {"okno": 20, "maks": 1.5}}, {"maks": 3.0},
    {"ili": {"sila": "polosa_10m", "okno": 20, "porog": 2.0}}, {"ili": {"sila": "vchera_polosa", "okno": 20, "porog": 2.0}},
    {"ili": {**ILI, "okno": 4}}, {"ili": {**ILI, "okno": 251}}, {"ili": {**ILI, "porog": 0.0}}, {"ili": {**ILI, "porog": float("nan")}},
])
def test_oshibki_ili(kw):
    """`ili` с `sila` не из z / polosa_doh (у любого из двух условий), с podtverzhdenie, stop, otn_10, obem_otkr, maks, плохие okno / porog — ошибка загрузки."""
    ili = kw.pop("ili", ILI)
    with pytest.raises(variant.VariantOshibka):
        var(ili=ili, **kw)


def test_ili_polosa_u_s2_zagruzhaetsya_i_hesh_otlichaetsya():
    """K64: `ili` с `polosa` у S2 больше не ошибка; хэш отличается от варианта без `ili`."""
    ili = {"sila": "polosa", "okno": 20, "porog": 2.0}
    assert var(ili=ili)
    assert variant.hesh(var(ili=ili)) != variant.hesh(var())


def test_ili_polosa_u_s1_po_prezhnemu_oshibka():
    """K64: запрет `ili` с `polosa` у S1 не снят."""
    with pytest.raises(variant.VariantOshibka):
        var(s1={**K.ro("z", 20, 1.5, 0.5), "ili": {"sila": "polosa", "okno": 20, "porog": 2.0}})


def test_ili_so_stop_zagruzhaetsya_i_hesh_otlichaetsya():
    """K63: `stop` с `ili` больше не ошибка; сочетание значимо — хэш отличается от варианта без `stop`."""
    assert var(ili=ILI, stop=1.5)
    assert variant.hesh(var(ili=ILI, stop=1.5)) != variant.hesh(var(ili=ILI))


def test_ili_s_osnovnoj_sila_ne_z_i_ne_polosa_doh_oshibka():
    with pytest.raises(variant.VariantOshibka):
        var(s2={**K.ro("polosa", 20, 2.0, 0.5), "ili": ILI})


def test_ili_dopustimo_z_i_polosa_doh_u_oboih_naborov():
    assert var(s1={**K.ro("z", 20, 2.0, 0.5), "ili": ILI}, s2={**K.ro("polosa_doh", 20, 2.0, 0.5), "ili": {"sila": "z", "okno": 20, "porog": 2.5}})
