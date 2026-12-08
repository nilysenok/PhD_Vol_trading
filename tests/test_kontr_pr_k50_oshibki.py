"""K50: ошибки загрузки `razryv_otkr.maks_signalov_storony`, `cel_storon`, `povtor` (значения, замена `maks_signalov`, обязательный `cel`, несовместимость между собой и с `vtoroj_den`, `uderzhanie_dnej`,
`limit`, `podtverzhdenie`, `stop`, `diapazon`, `ves.po_sile`) и допустимые сочетания (`porog_storon`, `zapret_korotkih`, `ili`, `ves.mnozhitel`)."""
import pytest

import kontr_pr_k50 as T
from moex_volatility.kontr.pravila import variant

POLYA = {"maks_signalov_storony": 3, "cel_storon": {"dlinnye": 0.5, "korotkie": 0.75}, "povtor": 1}
DRUGIE = {"vtoroj_den": {"vtoroj_den": "dobavit"}, "uderzhanie_dnej": {"uderzhanie_dnej": 1}, "limit": {"limit": {"dolya": 0.25, "srok": 3}}, "podtverzhdenie": {"podtverzhdenie": True}, "stop": {"stop": 0.5}}


def pr(pole, znachenie, **kw):
    """Набор правил S1 с одним из трёх полей (`maks_signalov` убран у `maks_signalov_storony`)."""
    ms = {"maks_signalov": None} if pole == "maks_signalov_storony" else {}
    return T.T.pravila(**ms, **{pole: znachenie}, **kw)


@pytest.mark.parametrize("pole", sorted(POLYA))
def test_dopustimoe_gruzitsya(pole):
    assert getattr(pr(pole, POLYA[pole]).razryv_otkr, pole) is not None or pole == "cel_storon"
    assert pr(pole, POLYA[pole]).razryv_otkr.maks_signalov == (None if pole == "maks_signalov_storony" else 5)


@pytest.mark.parametrize("znach", [0, -1, 2.5, True, "3"])
def test_maks_signalov_storony_znachenie(znach):
    with pytest.raises(variant.VariantOshibka):
        pr("maks_signalov_storony", znach)


def test_maks_signalov_storony_ne_vmeste_s_maks_signalov():
    with pytest.raises(variant.VariantOshibka, match="maks_signalov_storony"):
        T.T.pravila(maks_signalov_storony=3)                                                    # maks_signalov = 5 в базе блока


@pytest.mark.parametrize("cs", [{"dlinnye": 0.0, "korotkie": 0.5}, {"dlinnye": 0.5, "korotkie": 1.5}, {"dlinnye": -0.1, "korotkie": 0.5}, {"dlinnye": 0.5}, {"korotkie": 0.5},
                                {"dlinnye": float("nan"), "korotkie": 0.5}, {"dlinnye": 0.5, "korotkie": 0.5, "lishnee": 1}])
def test_cel_storon_znacheniya(cs):
    with pytest.raises(variant.VariantOshibka):
        pr("cel_storon", cs)


def test_cel_storon_trebuet_cel_bloka_a_granica_1_dopustima():
    with pytest.raises(variant.VariantOshibka, match="cel_storon"):
        pr("cel_storon", POLYA["cel_storon"], cel=None)
    assert pr("cel_storon", {"dlinnye": 1.0, "korotkie": 1.0}).razryv_otkr.cel_storon.korotkie == 1.0


@pytest.mark.parametrize("znach", [0, 3, -1, True, 1.5])
def test_povtor_znachenie(znach):
    with pytest.raises(variant.VariantOshibka):
        pr("povtor", znach)


@pytest.mark.parametrize("kw", [dict(cel=None), dict(vyhod_vremya="11:00"), dict(otn_10=True), dict(obem_otkr={"okno": 20, "maks": 2.0})])
def test_povtor_trebuet_cel_i_ne_sovmestim(kw):
    with pytest.raises(variant.VariantOshibka, match="povtor|otn_10|obem_otkr|vyhod"):
        pr("povtor", 1, **kw)


@pytest.mark.parametrize("a,b", [("maks_signalov_storony", "cel_storon"), ("maks_signalov_storony", "povtor"), ("cel_storon", "povtor")])
def test_tri_polya_mezhdu_soboj_ne_sovmestimy(a, b):
    ms = {"maks_signalov": None} if "maks_signalov_storony" in (a, b) else {}
    with pytest.raises(variant.VariantOshibka, match="вместе не определены"):
        T.T.pravila(**ms, **{a: POLYA[a], b: POLYA[b]})


@pytest.mark.parametrize("drugoe", sorted(DRUGIE))
@pytest.mark.parametrize("pole", sorted(POLYA))
def test_oshibka_s_polyami_drugih_krugov(pole, drugoe):
    with pytest.raises(variant.VariantOshibka):
        pr(pole, POLYA[pole], **DRUGIE[drugoe])


@pytest.mark.parametrize("pole", sorted(POLYA))
def test_oshibka_s_diapazonom_i_po_sile(pole):
    with pytest.raises(variant.VariantOshibka, match=pole):
        pr(pole, POLYA[pole], s1={"sila": "diapazon", "okno": 20, "porog": 0.0})
    with pytest.raises(variant.VariantOshibka, match=pole):
        pr(pole, POLYA[pole], pr_kw={"ves": {"po_sile": {"maks": 1.5}}})


@pytest.mark.parametrize("pole", sorted(POLYA))
def test_sovmestimost_s_polyami_kruga(pole):
    ili = {"sila": "polosa_doh", "okno": 5, "porog": 1.0}
    p = pr(pole, POLYA[pole], porog_storon={"dlinnye": 2.5, "korotkie": 2.0}, zapret_korotkih=True, ili=ili, pr_kw={"ves": {"mnozhitel": 2.0}})
    assert p.ves.mnozhitel == 2.0 and getattr(p.razryv_otkr, pole) is not None
