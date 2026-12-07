"""K37: ошибки загрузки новых полей по контракту `KARTOCHKA_24.md` (`razryv_otkr.maks_signalov`, `.otnositelno_indeksa`, `vhod_limit`, `dop.sobytie`); допустимое грузится."""
import dataclasses

import pytest

import kontr_pr_k28 as K
from moex_volatility.kontr.pravila import rang, variant

NET = {"srednyaya": {"tip": "net"}}


def dnevnoj(dop=None, **kw):
    return {"vhod": {"okno": 20, "porog": 2.0}, "vyhod": {**NET, "max_bar": 5}, **({"dop": dop} if dop else {}), **kw}


def gruzit(s):
    return variant.iz_slovarya({"id": "t", "S1": s, "S2": s})


def razryv(**kw):
    a = K.pravila_d("razryv_otkr", {**K.ro("z", 20, 1.5, 0.5), **kw})
    b = K.pravila_d("razryv_otkr", {**K.ro("polosa_razryva", 60, 4.0, 0.5), **kw})
    return variant.iz_slovarya({"id": "t", "S1": a, "S2": b, "den": "osnovnaya"})


def test_dopustimoe_gruzitsya():
    r = razryv(maks_signalov=3, otnositelno_indeksa=True)
    assert (r.S1.razryv_otkr.maks_signalov, r.S2.razryv_otkr.otnositelno_indeksa) == (3, True) and razryv().S1.razryv_otkr.maks_signalov is None
    assert razryv(maks_signalov=1, maks=6.0).S1.razryv_otkr.maks == 6.0
    v = gruzit(dnevnoj(vhod_limit={"x": 0.25, "dnej": 5})).S1.vhod_limit
    assert (v.x, v.dnej) == (0.25, 5) and gruzit(dnevnoj()).S1.vhod_limit is None and gruzit(dnevnoj(vhod_limit={"x": 1.5, "dnej": 1})).S2.vhod_limit.dnej == 1
    s = gruzit(dnevnoj({"sobytie": {"do": 0, "posle": 20}})).S1.dop.sobytie
    assert (s.do, s.posle) == (0, 20) and gruzit(dnevnoj({"sobytie": {"do": 20, "posle": 0}})).S1.dop.sobytie is not None


@pytest.mark.parametrize("kw", [{"maks_signalov": 0}, {"maks_signalov": -1}, {"otnositelno_indeksa": False}])
def test_razryv_otkr_oshibki(kw):
    with pytest.raises(variant.VariantOshibka, match="razryv_otkr.(maks_signalov|otnositelno_indeksa)"):
        razryv(**kw)


def test_maks_signalov_nechislo_oshibka_zagruzki():
    for x in (1.5, "3", True):
        with pytest.raises(variant.VariantOshibka, match="maks_signalov"):
            razryv(maks_signalov=x)


def test_otnositelno_indeksa_pri_sile_polosa_oshibka():
    a = K.pravila_d("razryv_otkr", {**K.ro("z", 20, 1.5, 0.5)})
    b = K.pravila_d("razryv_otkr", {**K.ro("polosa", 20, 1.5, 0.5), "otnositelno_indeksa": True})
    with pytest.raises(variant.VariantOshibka, match="otnositelno_indeksa.*polosa"):
        variant.iz_slovarya({"id": "t", "S1": a, "S2": b, "den": "osnovnaya"})


@pytest.mark.parametrize("vl,pochemu", [({"x": 0.0, "dnej": 1}, "vhod_limit.x"), ({"x": -0.5, "dnej": 1}, "vhod_limit.x"), ({"x": float("inf"), "dnej": 1}, "vhod_limit.x"),
                                        ({"x": 0.5, "dnej": 0}, "dnej"), ({"x": 0.5, "dnej": 6}, "dnej")])
def test_vhod_limit_oshibki(vl, pochemu):
    with pytest.raises(variant.VariantOshibka, match=pochemu):
        gruzit(dnevnoj(vhod_limit=vl))


def test_vhod_limit_dnej_ne_celoe_i_neizvestnyj_klyuch():
    with pytest.raises(variant.VariantOshibka, match="целое"):
        gruzit(dnevnoj(vhod_limit={"x": 0.5, "dnej": 1.5}))
    with pytest.raises(variant.VariantOshibka, match="неизвестные ключи"):
        gruzit(dnevnoj(vhod_limit={"x": 0.5, "dnej": 1, "y": 1}))


def test_vhod_limit_s_blokom_oshibka():
    d = K.pravila_d("razryv_otkr", K.ro("z", 20, 1.5, 0.5), vhod_limit={"x": 0.5, "dnej": 1})
    with pytest.raises(variant.VariantOshibka, match="vhod_limit.*несовместимо"):
        variant.iz_slovarya({"id": "t", "S1": d, "S2": d, "den": "osnovnaya"})


@pytest.mark.parametrize("sb,pochemu", [({"do": -1, "posle": 0}, "sobytie.do"), ({"do": 21, "posle": 0}, "sobytie.do"), ({"do": 0, "posle": -1}, "sobytie.posle"), ({"do": 0, "posle": 21}, "sobytie.posle")])
def test_sobytie_oshibki(sb, pochemu):
    with pytest.raises(variant.VariantOshibka, match=pochemu):
        gruzit(dnevnoj({"sobytie": sb}))


def test_sobytie_nedelya_i_rang_oshibka():
    s = dnevnoj({"sobytie": {"do": 3, "posle": 3}})
    with pytest.raises(variant.VariantOshibka, match="1w"):
        gruzit({**s, "tf_signala": "1w"})
    p = gruzit(s).S1
    with pytest.raises(variant.VariantOshibka, match="rang"):
        variant.proverit(dataclasses.replace(p, rang=rang.Rang("nedelya", 1, 1, "z", 20)), "S1")


def test_novye_polya_v_setke_i_ansambl_chislovye():
    """`vhod_limit.x` и `dop.sobytie.posle` — числовые поля: доступны для сетки и шагов проверки (`primenit`)."""
    p = gruzit(dnevnoj({"sobytie": {"do": 3, "posle": 3}}, vhod_limit={"x": 0.5, "dnej": 1})).S1
    q = variant.primenit(p, {"vhod_limit.x": 1.0, "vhod_limit.dnej": 2, "dop.sobytie.do": 5})
    assert (q.vhod_limit.x, q.vhod_limit.dnej, q.dop.sobytie.do) == (1.0, 2, 5)
