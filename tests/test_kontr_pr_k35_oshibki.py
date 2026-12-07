"""K35: ошибки загрузки блоков `impuls`, `lozhnyj_proboj` и поля `dop.obem_z` — по контракту `KARTOCHKA_22.md`; допустимое грузится; `den`, взаимное исключение блоков, `sila` / `uroven` по стратегиям."""
import json

import pytest

import kontr_pr_k35 as K
from moex_volatility.kontr.pravila import variant

NET = {"srednyaya": {"tip": "net"}}


def karta_i(blok, sid="S1", den="osnovnaya", **kw):
    a, b = K.pravila_d("impuls", blok, **kw), K.pravila_d("impuls", K.ip_("polosa" if sid == "S1" else "z"), **kw)
    return variant.iz_slovarya({"id": "n", "S1": a if sid == "S1" else b, "S2": b if sid == "S1" else a, "den": den})


def karta_l(blok, sid="S1", den="osnovnaya", **kw):
    a, b = K.pravila_d("lozhnyj_proboj", blok, **kw), K.pravila_d("lozhnyj_proboj", K.lp_("polosa", 5, 1.0) if sid == "S1" else K.lp_(), **kw)
    return variant.iz_slovarya({"id": "n", "S1": a if sid == "S1" else b, "S2": b if sid == "S1" else a, "den": den})


def test_dopustimoe_gruzitsya():
    for blok in (K.ip_(), K.ip_(okno=250, porog=0.01), K.ip_(cel=1.0, vyhod_vremya="18:50"), K.ip_(vremya="09:50"), K.ip_(vremya="18:50", vyhod_vremya="09:50"), {}):
        assert karta_i(blok).S1.impuls is not None
    assert karta_i({}).S1.impuls == variant.ip.Impuls() and karta_i(K.ip_("polosa"), "S2").S2.impuls.sila == "polosa"
    for blok in (K.lp_(), K.lp_(okno=20, cel=0.01), K.lp_(do_vremeni="09:50", cel=5.0, vyhod_vremya="18:50"), {}):
        assert karta_l(blok).S1.lozhnyj_proboj is not None
    for blok in (K.lp_("polosa", 5, 0.01), K.lp_("polosa", 250, 6.0, cel=2.0)):
        assert karta_l(blok, "S2").S2.lozhnyj_proboj is not None
    assert karta_i(K.ip_(), napravleniya="dlinnye").S1.impuls is not None
    assert karta_l(K.lp_(), trend={"rezhim": "po_trendu", "tf": "1d", "okno": 200}, rynok={"rezhim": "vyshe", "tf": "1d", "okno": 200}).S1.lozhnyj_proboj is not None


@pytest.mark.parametrize("blok", [
    K.ip_(okno=4), K.ip_(okno=251), K.ip_(porog=0.0), K.ip_(porog=-1.0), K.ip_(porog=float("nan")), K.ip_(sila="x"), K.ip_(cel=0.0), K.ip_(cel=1.01), K.ip_(cel=float("inf")),
    K.ip_(vremya="09:40"), K.ip_(vremya="19:00"), K.ip_(vremya="10:55"), K.ip_(vremya="1050"), K.ip_(vremya=None), K.ip_(vyhod_vremya="19:00"), K.ip_(vyhod_vremya="10:05"),
    {**K.ip_(), "okno": 5.5}, {**K.ip_(), "okno": True}, {**K.ip_(), "porog": "2.0"}, {**K.ip_(), "lishnee": 1},
])
def test_znacheniya_impuls_vne_dopuska(blok):
    with pytest.raises(variant.VariantOshibka):
        karta_i(blok)


@pytest.mark.parametrize("blok", [
    K.lp_(okno=0), K.lp_(okno=21), K.lp_(porog=2.0), K.lp_(uroven="x"), K.lp_(cel=0.0), K.lp_(cel=-1.0), K.lp_(cel=float("nan")), K.lp_(do_vremeni="09:40"), K.lp_(do_vremeni="19:00"),
    K.lp_(do_vremeni="16:55"), K.lp_(do_vremeni=None), K.lp_(vyhod_vremya="09:40"), K.lp_(vyhod_vremya="19:00"), {**K.lp_(), "okno": 2.5}, {**K.lp_(), "lishnee": 1},
])
def test_znacheniya_lozhnyj_proboj_ekstremum_vne_dopuska(blok):
    with pytest.raises(variant.VariantOshibka):
        karta_l(blok)


@pytest.mark.parametrize("blok", [
    K.lp_("polosa", 4, 1.0), K.lp_("polosa", 251, 1.0), K.lp_("polosa", 20, None), K.lp_("polosa", 20, 0.0), K.lp_("polosa", 20, -1.0), K.lp_("polosa", 20, float("nan")),
])
def test_znacheniya_lozhnyj_proboj_polosa_vne_dopuska(blok):
    with pytest.raises(variant.VariantOshibka):
        karta_l(blok, "S2")


def test_sila_i_uroven_po_strategiyam():
    with pytest.raises(variant.VariantOshibka):
        variant.iz_slovarya({"id": "n", "S1": K.pravila_d("impuls", K.ip_("polosa")), "S2": K.pravila_d("impuls", K.ip_("polosa")), "den": "osnovnaya"})
    with pytest.raises(variant.VariantOshibka):
        variant.iz_slovarya({"id": "n", "S1": K.pravila_d("impuls", K.ip_("z")), "S2": K.pravila_d("impuls", K.ip_("z")), "den": "osnovnaya"})
    with pytest.raises(variant.VariantOshibka):
        variant.iz_slovarya({"id": "n", "S1": K.pravila_d("lozhnyj_proboj", K.lp_("polosa", 5, 1.0)), "S2": K.pravila_d("lozhnyj_proboj", K.lp_("polosa", 5, 1.0)), "den": "osnovnaya"})
    with pytest.raises(variant.VariantOshibka):
        variant.iz_slovarya({"id": "n", "S1": K.pravila_d("lozhnyj_proboj", K.lp_()), "S2": K.pravila_d("lozhnyj_proboj", K.lp_()), "den": "osnovnaya"})


OBSCHIE = [
    {"tf_signala": "1d", "tf_vhoda": "1d"}, {"tf_signala": "1h", "tf_vhoda": "10m"}, {"sessii": "vse"}, {"vhod": {"okno": 20, "porog": 2.0, "baza": "otnositelno_indeksa"}},
    {"vyhod": {"srednyaya": {"tip": "z", "z": 0.5}}}, {"vyhod": {**NET, "max_bar": 5}}, {"vyhod": {**NET, "stop_atr": 2.0}}, {"otbor": {"n_sil": 3}}, {"ansambl": {"vhod.okno": [10, 20]}},
    {"parametry": {"rezhim": "svoi", "setka": {"vhod.okno": [10, 20]}}}, {"dop": {"rezhim_vol_max": 1.5}}, {"dop": {"obem_z": {"okno": 20, "porog": 1.0}}}, {"dop": {"cena_z": {"okno": 20, "porog": 1.0}}},
    {"obem": {"min_obem": {"okno": 4, "doli": 0.5}}}, {"rang": {"period": "nedelya", "okno": 1, "n": 3, "sila": "z", "sila_okno": 60, "porog": None}},
]


@pytest.mark.parametrize("karta", [karta_i, karta_l])
@pytest.mark.parametrize("kw", OBSCHIE, ids=lambda k: next(iter(k)) + ":" + json.dumps(next(iter(k.values())))[:30])
def test_vne_kontrakta_oshibka_zagruzki(karta, kw):
    with pytest.raises(variant.VariantOshibka):
        karta(K.ip_() if karta is karta_i else K.lp_(), **kw)


def test_den_i_vzaimnoe_isklyuchenie_s_drugimi_blokami():
    with pytest.raises(variant.VariantOshibka, match="den"):
        karta_i(K.ip_(), den="fajl")
    with pytest.raises(variant.VariantOshibka, match="den"):
        karta_l(K.lp_(), den="fajl")
    for kw in ({"nochnoj": K.nj()}, {"razryv_otkr": K.ro()}, {"lozhnyj_proboj": K.lp_()}):
        with pytest.raises(variant.VariantOshibka):
            karta_i(K.ip_(), **kw)
    for kw in ({"nochnoj": K.nj()}, {"razryv_otkr": K.ro()}, {"impuls": K.ip_()}):
        with pytest.raises(variant.VariantOshibka):
            karta_l(K.lp_(), **kw)


@pytest.mark.parametrize("obem,oshibka", [({"okno": 4, "porog": 1.0}, True), ({"okno": 251, "porog": 1.0}, True), ({"okno": 5, "porog": 0.0}, True), ({"okno": 5, "porog": -1.0}, True),
                                          ({"okno": 5, "porog": float("inf")}, True), ({"okno": 5}, True), ({"porog": 1.0}, True), ({"okno": 5.5, "porog": 1.0}, True),
                                          ({"okno": 5, "porog": 1.0}, False), ({"okno": 250, "porog": 7.0}, False), ({"okno": 60, "porog": 0.01}, False)])
def test_dop_obem_z_dopusk(obem, oshibka):
    s = {"vhod": {"okno": 20, "porog": 2.0}, "vyhod": {**NET, "max_bar": 5}, "dop": {"obem_z": obem}}
    if oshibka:
        with pytest.raises(variant.VariantOshibka):
            variant.iz_slovarya({"id": "t", "S1": s, "S2": s})
    else:
        assert variant.iz_slovarya({"id": "t", "S1": s, "S2": s}).S1.dop.obem_z.okno == obem["okno"]


def test_obem_z_v_setke_i_ansamble_primenyaetsya():
    s = {"vhod": {"okno": 20, "porog": 2.0}, "vyhod": {**NET, "max_bar": 5}, "dop": {"obem_z": {"okno": 20, "porog": 2.0}}}
    p = variant.iz_slovarya({"id": "t", "S1": s, "S2": s}).S1
    assert variant.primenit(p, {"dop.obem_z.porog": 1.0}).dop.obem_z.porog == 1.0
    with pytest.raises(variant.VariantOshibka):
        variant.primenit(variant.iz_slovarya({"id": "t", "S1": {**s, "dop": {}}, "S2": s}).S1, {"dop.obem_z.porog": 1.0})        # блок null
