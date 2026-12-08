"""K61: ошибки загрузки `razryv_otkr.dobor`, `razryv_otkr.tolpa` (значения, обязательные ключи, лишние ключи, `brat` > `maks_signalov`, проверка загрузки `mnozhitel` · (1 + dolya) · maks_signalov ≤ 17,
несовместимость с прочими необязательными полями блока и весами); допустимые сочетания: база AR01 (`ves.mnozhitel`, `ves.posle`, `zapas_do_celi`, `porog_storon`, `zapret_korotkih`, `ili`, `maks_signalov`)."""
import pytest

import kontr_pr_k53 as H
import test_kontr_pr_k53_oshibki as E53
import test_kontr_pr_k59_oshibki as E59
from moex_volatility.kontr.pravila import variant

PS, ILI, POSLE = E53.PS, E53.ILI, E59.POSLE
DOB = {"shag": 0.5, "dolya": 0.3}
TOL = {"brat": 2}
AR01 = dict(porog_storon=PS, zapret_korotkih=True, zapas_do_celi=0.3, ili=ILI, maks_signalov=5)


def zagruzka(**kw):
    return H.pravila_s(okno=5, porog=1.5, **kw)


def oshibka(**kw):
    with pytest.raises(variant.VariantOshibka):
        zagruzka(**kw)


def test_polya_gruzyatsya():
    r = zagruzka(dobor=DOB, tolpa=TOL).razryv_otkr
    assert (r.dobor.shag, r.dobor.dolya, r.tolpa.brat) == (0.5, 0.3, 2)
    assert zagruzka(dobor={"shag": 1, "dolya": 1}).razryv_otkr.dobor.dolya == 1.0


# ---- dobor ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kw", [{"shag": 0}, {"shag": -0.5}, {"shag": float("nan")}, {"shag": float("inf")}, {"shag": "0.5"}, {"shag": True}, {"shag": None}, {"dolya": 0}, {"dolya": -0.1}, {"dolya": 1.01},
                                {"dolya": float("nan")}, {"dolya": "0.3"}, {"dolya": True}, {"dolya": None}, {"lishnee": 1}])
def test_dobor_nedopustimye_znacheniya(kw):
    oshibka(dobor={**DOB, **kw})


@pytest.mark.parametrize("ubrat", ["shag", "dolya"])
def test_dobor_obyazatelnye_klyuchi(ubrat):
    oshibka(dobor={k: v for k, v in DOB.items() if k != ubrat})
    oshibka(dobor={})


def test_dobor_granicy_dopustimy():
    for kw in ({"shag": 0.001}, {"shag": 5.0}, {"dolya": 1.0}, {"dolya": 0.001}):
        zagruzka(dobor={**DOB, **kw}, maks_signalov=5, pr_kw={"ves": {"mnozhitel": 1.5}} if kw.get("dolya") == 1.0 else None)


def test_dobor_trebuet_maks_signalov():
    oshibka(dobor=DOB, maks_signalov=None)


def test_dobor_proverka_zagruzki_razmera():
    """mnozhitel · (1 + dolya) · maks_signalov ≤ 17: 2,6 · 1,3 · 5 = 16,9 — допустимо; 2,7 · 1,3 · 5 = 17,55 — ошибка; граница 17 включена (1,7 · 2 · 5)."""
    zagruzka(dobor=DOB, pr_kw={"ves": {"mnozhitel": 2.6}})
    oshibka(dobor=DOB, pr_kw={"ves": {"mnozhitel": 2.7}})
    zagruzka(dobor={"shag": 0.5, "dolya": 1.0}, pr_kw={"ves": {"mnozhitel": 1.7}})
    oshibka(dobor={"shag": 0.5, "dolya": 1.0}, pr_kw={"ves": {"mnozhitel": 1.71}})
    zagruzka(dobor=DOB, maks_signalov=13)                                         # mnozhitel 1 · 1,3 · 13 = 16,9
    oshibka(dobor=DOB, maks_signalov=14)


def test_dobor_s_ves_posle_uchityvaet_koef_bolshe_1():
    zagruzka(dobor=DOB, pr_kw={"ves": {"mnozhitel": 2.6, "posle": POSLE}})
    oshibka(dobor=DOB, pr_kw={"ves": {"mnozhitel": 2.6, "posle": {**POSLE, "koef": 1.5}}})


@pytest.mark.parametrize("kw", [{"cel2": {"dolya": 0.5, "cel": 1.0}}, {"otbor_po_itogu": {"min_sdelok": 2}}, {"dolya_oborota": E53.DOLYA}], ids=["cel2", "otbor_po_itogu", "dolya_oborota"])
def test_dobor_pri_polyah_s_sostavnymi_sdelkami_oshibka(kw):
    oshibka(dobor=DOB, **kw)


@pytest.mark.parametrize("ves", [{"po_sigme": {"okno": 20, "znak": "obratno", "predel": 1.3}}, {"tormoz": {"prosadka": 2.0, "koef": 0.5}}, {"na_den": {"byudzhet": 5.0, "predel": 3.0}},
                                 {"po_sile": {"maks": 2.0}}, {"storony": {"dlinnye": 1.0, "korotkie": 1.0}}], ids=lambda k: ",".join(k))
def test_dobor_pri_vese_s_zapisyu_sdelki_oshibka(ves):
    oshibka(dobor=DOB, pr_kw={"ves": {"mnozhitel": 1.0, **ves}})


# ---- tolpa ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("brat", [0, -1, 1.5, 2.0, True, "2", None, 6, 17])
def test_tolpa_nedopustimyj_brat(brat):
    oshibka(tolpa={"brat": brat})


def test_tolpa_brat_bolshe_maks_signalov_oshibka_i_granica():
    zagruzka(tolpa={"brat": 5}, maks_signalov=5)
    oshibka(tolpa={"brat": 6}, maks_signalov=5)
    zagruzka(tolpa={"brat": 1}, maks_signalov=1)


def test_tolpa_obyazatelnyj_klyuch_i_lishnie():
    oshibka(tolpa={})
    oshibka(tolpa={"brat": 2, "lishnee": 1})


def test_tolpa_pri_otbor_po_itogu_oshibka():
    zagruzka(otbor_po_itogu={"min_sdelok": 2})
    zagruzka(tolpa=TOL, pauza_bumagi=3)
    oshibka(tolpa=TOL, otbor_po_itogu={"min_sdelok": 2})


def test_tolpa_trebuet_maks_signalov():
    oshibka(tolpa=TOL, maks_signalov=None)


# ---- общее ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("pole", [{"dobor": DOB}, {"tolpa": TOL}], ids=lambda k: ",".join(k))
@pytest.mark.parametrize("kw", E53.DRUGIE, ids=lambda k: ",".join(k))
def test_pole_pri_drugih_polyah_bloka_oshibka(pole, kw):
    zagruzka(**kw)
    oshibka(**pole, **kw)


@pytest.mark.parametrize("pole", [{"dobor": DOB}, {"tolpa": TOL}], ids=lambda k: ",".join(k))
@pytest.mark.parametrize("pr_kw", [{"ves": {"mnozhitel": 2.0, "po_sile": {"maks": 2.0}}}, {"ves": {"mnozhitel": 2.0, "storony": {"dlinnye": 1.0, "korotkie": 1.0}}}], ids=["po_sile", "storony"])
def test_pole_pri_ves_po_sile_ili_storony_oshibka(pole, pr_kw):
    oshibka(pr_kw=pr_kw, **pole)


@pytest.mark.parametrize("sila", ["polosa", "polosa_razryva", "polosa_10m", "diapazon", "vchera_z", "vchera_polosa"])
@pytest.mark.parametrize("pole", [{"dobor": DOB}, {"tolpa": TOL}], ids=lambda k: ",".join(k))
def test_pole_pri_sile_ne_iz_dopustimyh_oshibka(pole, sila):
    oshibka(sila=sila, **pole)


@pytest.mark.parametrize("pole", [{"dobor": DOB}, {"tolpa": TOL}, {"dobor": DOB, "tolpa": TOL}], ids=lambda k: ",".join(k))
def test_polya_vmeste_s_bazoj_ar01(pole):
    r = zagruzka(pr_kw={"ves": {"mnozhitel": 2.6, "posle": POSLE}}, **AR01, **pole)
    assert r.razryv_otkr.zapas_do_celi == 0.3 and r.ves.posle.dnej == 2 and r.ves.mnozhitel == 2.6
    for k in pole:
        assert getattr(r.razryv_otkr, k) is not None


@pytest.mark.parametrize("pole", [{"dobor": DOB}, {"tolpa": TOL}], ids=lambda k: ",".join(k))
def test_polya_vmeste_s_polyami_k57_k60(pole):
    r = zagruzka(pauza_bumagi=3, otrasl_odin=E59.OD, vchera_obem=E59.VO, sklonnost={"okno": 250, "maks": -0.05}, bez_bumag=["MTLR"], filtr_korotkih={"vid": "trend", "okno": 50, "znak": "nizhe"}, **pole)
    assert r.razryv_otkr.pauza_bumagi == 3
