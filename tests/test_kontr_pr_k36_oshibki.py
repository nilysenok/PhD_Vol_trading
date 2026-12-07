"""K36: ошибки загрузки новых полей по контракту `KARTOCHKA_23.md` (`razryv_otkr.maks`, `.stop`, `dop.ibs`, `dop.shirota`); допустимое грузится; прежнее поведение допусков `dop.*` сохранено."""
import dataclasses

import pytest

import kontr_pr_k28 as K
from moex_volatility.kontr.pravila import rang, variant

NET = {"srednyaya": {"tip": "net"}}


def dnevnoj(**dop):
    return {"vhod": {"okno": 20, "porog": 2.0}, "vyhod": {**NET, "max_bar": 5}, "dop": dop}


def gruzit(s):
    return variant.iz_slovarya({"id": "t", "S1": s, "S2": s})


def razryv(**kw):
    a = K.pravila_d("razryv_otkr", {**K.ro("z", 20, 1.5, 0.5), **kw})
    b = K.pravila_d("razryv_otkr", {**K.ro("polosa_razryva", 60, 4.0, 0.5), **kw})
    return variant.iz_slovarya({"id": "t", "S1": a, "S2": b, "den": "osnovnaya"})


def test_dopustimoe_gruzitsya():
    assert razryv(maks=6.0, stop=1.0).S1.razryv_otkr.maks == 6.0 and razryv(stop=0.5).S2.razryv_otkr.stop == 0.5 and razryv().S1.razryv_otkr.maks is None
    assert gruzit(dnevnoj(ibs={"porog": 0.5})).S1.dop.ibs.porog == 0.5 and gruzit(dnevnoj(ibs={"porog": 0.01})).S1.dop.ibs is not None
    s = gruzit(dnevnoj(shirota={"okno": 5, "porog": 0.1, "dolya_min": 0.0, "dolya_max": 1.0})).S1.dop.shirota
    assert (s.okno, s.dolya_min, s.dolya_max) == (5, 0.0, 1.0)
    assert gruzit(dnevnoj(shirota={"okno": 250, "porog": 2.0})).S1.dop.shirota.dolya_min is None      # границы null (оба) допустимы
    assert gruzit(dnevnoj(shirota={"okno": 20, "porog": 2.0, "dolya_min": 0.3, "dolya_max": 0.3})).S1.dop.shirota is not None


@pytest.mark.parametrize("kw", [{"maks": 1.5}, {"maks": 1.0}, {"maks": float("inf")}, {"stop": 0.0}, {"stop": -1.0}, {"stop": float("nan")}])
def test_maks_i_stop_oshibki(kw):
    with pytest.raises(variant.VariantOshibka, match="razryv_otkr.(maks|stop)"):
        razryv(**kw)


def test_maks_pri_sile_polosa_oshibka():
    a = K.pravila_d("razryv_otkr", {**K.ro("z", 20, 1.5, 0.5)})
    b = K.pravila_d("razryv_otkr", {**K.ro("polosa", 20, 1.5, 0.5), "maks": 6.0})
    with pytest.raises(variant.VariantOshibka, match="maks.*polosa"):
        variant.iz_slovarya({"id": "t", "S1": a, "S2": b, "den": "osnovnaya"})


@pytest.mark.parametrize("ibs", [{"porog": 0.0}, {"porog": -0.1}, {"porog": 0.51}, {"porog": 1.0}])
def test_ibs_porog_oshibka(ibs):
    with pytest.raises(variant.VariantOshibka, match="dop.ibs.porog"):
        gruzit(dnevnoj(ibs=ibs))


@pytest.mark.parametrize("sh,pochemu", [
    ({"okno": 4, "porog": 2.0}, "okno"), ({"okno": 251, "porog": 2.0}, "okno"), ({"okno": 20, "porog": 0.0}, "porog"), ({"okno": 20, "porog": -1.0}, "porog"),
    ({"okno": 20, "porog": 2.0, "dolya_min": -0.1}, "dolya_min"), ({"okno": 20, "porog": 2.0, "dolya_max": 1.1}, "dolya_max"),
    ({"okno": 20, "porog": 2.0, "dolya_min": 0.5, "dolya_max": 0.4}, "dolya_min больше"),
])
def test_shirota_oshibki(sh, pochemu):
    with pytest.raises(variant.VariantOshibka, match=pochemu):
        gruzit(dnevnoj(shirota=sh))


def test_shirota_nedelya_i_rang_oshibka():
    s = dnevnoj(shirota={"okno": 20, "porog": 2.0})
    with pytest.raises(variant.VariantOshibka, match="1w"):
        gruzit({**s, "tf_signala": "1w"})
    p = gruzit(s).S1
    with pytest.raises(variant.VariantOshibka, match="rang"):
        variant.proverit(dataclasses.replace(p, rang=rang.Rang("nedelya", 1, 1, "z", 20)), "S1")


def test_dop_s_blokom_razryv_otkr_ne_opredelen_i_prezhnie_dopuski_te_zhe():
    d = K.pravila_d("razryv_otkr", K.ro("z", 20, 1.5, 0.5), dop={"ibs": {"porog": 0.1}})
    with pytest.raises(variant.VariantOshibka, match="dop"):
        variant.iz_slovarya({"id": "t", "S1": d, "S2": d, "den": "osnovnaya"})
    for dop, msg in (({"rezhim_vol_max": 0.0}, "rezhim_vol_max"), ({"rezhim_vol_min": -1.0}, "rezhim_vol_min"), ({"serija": {"n": 21, "k": 1}}, "serija.n"),
                     ({"serija": {"n": 3, "k": 4}}, "serija.k"), ({"serija": {"n": 1, "k": 1}}, "serija.n")):
        with pytest.raises(variant.VariantOshibka, match=msg):
            gruzit(dnevnoj(**dop))
