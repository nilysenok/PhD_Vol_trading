"""K38: ошибки загрузки и допуски `razryv_otkr.otn_10`, `otbor.oborot`; граничные значения; описание полей (`opisanie_poley`) полное."""
import pytest

import kontr_pr_k28 as K
from moex_volatility.kontr.pravila import variant

OB = {"okno": 60, "n": 3, "storona": "verh"}


def zagruzit(blok=None, ob=None, imya="razryv_otkr", sila="z", **kw):
    """Вариант: S1 с блоком `imya` (по умолчанию `razryv_otkr`, S1 `z`), `otbor.oborot` = ob; kw — поля набора правил."""
    blok = blok if blok is not None else K.ro(sila, 5, 1.5)
    s = K.pravila_d(imya, blok, **({"otbor": {"oborot": ob}} if ob else {}), **kw)
    return variant.iz_slovarya({"id": "k38_o", "S1": s, "S2": K.pravila_d(imya, K.ro("polosa_razryva", 5, 1.5) if imya == "razryv_otkr" else blok, **kw), "den": "osnovnaya"})


def dnevnoj(ob, **kw):
    s = {"vhod": {"okno": 20, "porog": 2.0}, "vyhod": {"srednyaya": {"tip": "net"}, "max_bar": 5}, "otbor": {"oborot": ob, **kw.pop("otbor", {})}, **kw}
    return variant.iz_slovarya({"id": "k38_d", "S1": s, "S2": s})


@pytest.mark.parametrize("okno", [60, 250, 500])
@pytest.mark.parametrize("n", [1, 8, 16])
@pytest.mark.parametrize("storona", ["verh", "niz"])
def test_dopustimye_znacheniya(okno, n, storona):
    ob = {"okno": okno, "n": n, "storona": storona}
    assert dnevnoj(ob).S1.otbor.oborot.n == n
    assert zagruzit(ob=ob).S1.otbor.oborot.okno == okno


@pytest.mark.parametrize("ob,tekst", [
    ({"okno": 59, "n": 3, "storona": "verh"}, "okno"), ({"okno": 501, "n": 3, "storona": "verh"}, "okno"),
    ({"okno": 60, "n": 0, "storona": "verh"}, "n:"), ({"okno": 60, "n": 17, "storona": "verh"}, "n:"),
    ({"okno": 60, "n": 3, "storona": "sredina"}, "storona"), ({"okno": 60, "n": 3}, "oborot"), ({"okno": 60.5, "n": 3, "storona": "verh"}, "oborot"),
    ({"okno": 60, "n": 3, "storona": "verh", "lishnee": 1}, "oborot"),
])
def test_oshibki_oborot(ob, tekst):
    with pytest.raises(variant.VariantOshibka, match=tekst):
        dnevnoj(ob)


def test_oborot_nesovmestim_s_n_sil_pribylnost_i_drugimi_blokami():
    with pytest.raises(variant.VariantOshibka, match="n_sil"):
        dnevnoj(OB, otbor={"n_sil": 3})
    with pytest.raises(variant.VariantOshibka, match="pribylnost"):
        dnevnoj(OB, otbor={"pribylnost": {"okno_let": 2, "min_summa": 0.0}})
    for imya in ("nochnoj", "impuls", "lozhnyj_proboj"):
        blok = {"nochnoj": K.nj(), "impuls": {"sila": "z", "vremya": "10:50", "okno": 5, "porog": 2.0}, "lozhnyj_proboj": {"uroven": "ekstremum", "okno": 1, "porog": None, "do_vremeni": "16:50"}}[imya]
        with pytest.raises(variant.VariantOshibka, match="oborot"):
            zagruzit(blok, OB, imya=imya, napravleniya="dlinnye") if imya == "nochnoj" else zagruzit(blok, OB, imya=imya)
    assert zagruzit(ob=OB).S1.otbor.oborot.storona == "verh"                                     # razryv_otkr — допустим


@pytest.mark.parametrize("pole", [{"otn_10": False}, {"otn_10": 1}, {"otn_10": "da"}])
def test_otn_10_tolko_true_ili_null(pole):
    with pytest.raises(variant.VariantOshibka):
        zagruzit({**K.ro("z", 5, 1.5), **pole})


@pytest.mark.parametrize("dop", [{"otnositelno_indeksa": True}, {"maks": 3.0}, {"stop": 0.5}])
def test_otn_10_nesovmestim(dop):
    with pytest.raises(variant.VariantOshibka, match="otn_10"):
        zagruzit({**K.ro("z", 5, 1.5), "otn_10": True, **dop})


def test_otn_10_s_polosa_oshibka_a_polosa_razryva_i_z_dopustimy():
    with pytest.raises(variant.VariantOshibka, match="otn_10"):
        variant.iz_slovarya({"id": "k38_p", "S1": K.pravila_d("razryv_otkr", {**K.ro("z", 5, 1.5)}), "S2": K.pravila_d("razryv_otkr", {**K.ro("polosa", 5, 1.5), "otn_10": True}), "den": "osnovnaya"})
    v = variant.iz_slovarya({"id": "k38_ok", "S1": K.pravila_d("razryv_otkr", {**K.ro("z", 5, 1.5, cel=0.5), "otn_10": True}),
                             "S2": K.pravila_d("razryv_otkr", {**K.ro("polosa_razryva", 5, 1.5, cel=0.5), "otn_10": True}), "den": "osnovnaya"})
    assert v.S1.razryv_otkr.otn_10 is True and v.S2.razryv_otkr.otn_10 is True


def test_opisanie_poley_polnoe():
    puti = [p for p, _ in variant.opisanie_poley()]
    assert {"razryv_otkr.otn_10", "otbor.oborot.okno", "otbor.oborot.n", "otbor.oborot.storona"} <= set(puti)
