"""K59: ошибки загрузки `ves.tormoz`, `razryv_otkr.otrasl_odin`, `razryv_otkr.vchera_obem` (значения, обязательные ключи, лишние ключи, несовместимость с прочими необязательными полями блока и весами);
допустимые сочетания: `ves.mnozhitel`, `ves.posle`, `ves.po_sigme`, `zapas_do_celi`, `porog_storon`, `zapret_korotkih`, `ili`, `maks_signalov` (база круга AR01)."""
import pytest

import kontr_pr_k53 as H
import test_kontr_pr_k53_oshibki as E53
from moex_volatility.kontr.pravila import variant

PS, ILI, DRUGIE = E53.PS, E53.ILI, E53.DRUGIE
POSLE = {"ishod": "ubytok", "dnej": 2, "koef": 0.5}
TOR = {"prosadka": 2.0, "koef": 0.5}
OD = {"gruppy": "otrasli", "porog": 1.0, "rezhim": "odin"}
VO = {"okno": 20, "maks": 1.5}
BAZA = dict(maks_signalov=5)


def zagruzka(**kw):
    return H.pravila_s(okno=5, porog=1.5, **kw)


def oshibka(**kw):
    with pytest.raises(variant.VariantOshibka):
        zagruzka(**kw)


def ves(**kw):
    return dict(pr_kw={"ves": {"mnozhitel": 1.0, "tormoz": TOR, **kw}}, **BAZA)


# ---- ves.tormoz -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_tormoz_gruzitsya():
    t = zagruzka(**ves()).ves.tormoz
    assert (t.prosadka, t.koef) == (2.0, 0.5)
    assert zagruzka(**ves(mnozhitel=3.0)).ves.mnozhitel == 3.0


@pytest.mark.parametrize("kw", [{"prosadka": 0}, {"prosadka": -1.0}, {"prosadka": float("nan")}, {"prosadka": float("inf")}, {"prosadka": "2"}, {"prosadka": True}, {"prosadka": None},
                                {"koef": 0}, {"koef": -0.5}, {"koef": float("nan")}, {"koef": float("inf")}, {"koef": "0.5"}, {"koef": True}, {"koef": None}, {"lishnee": 1}])
def test_tormoz_nedopustimye_znacheniya(kw):
    with pytest.raises(variant.VariantOshibka):
        zagruzka(**ves(tormoz={**TOR, **kw}))


@pytest.mark.parametrize("ubrat", ["prosadka", "koef"])
def test_tormoz_obyazatelnye_klyuchi(ubrat):
    with pytest.raises(variant.VariantOshibka):
        zagruzka(**ves(tormoz={k: v for k, v in TOR.items() if k != ubrat}))
    with pytest.raises(variant.VariantOshibka):
        zagruzka(**ves(tormoz={}))


def test_tormoz_trebuet_maks_signalov_i_blok_razryv_otkr():
    zagruzka(**ves())
    with pytest.raises(variant.VariantOshibka):
        zagruzka(pr_kw={"ves": {"mnozhitel": 1.0, "tormoz": TOR}}, maks_signalov=None)


@pytest.mark.parametrize("mn,q,m,ok", [(3.0, 0.5, 5, True), (3.4, 0.5, 5, True), (3.5, 0.5, 5, False), (2.0, 1.7, 5, True), (2.0, 1.8, 5, False), (1.0, 0.5, 17, True), (1.0, 2.0, 17, False)])
def test_predel_mnozhitel_koef_maks_signalov_17(mn, q, m, ok):
    kw = dict(pr_kw={"ves": {"mnozhitel": mn, "tormoz": {**TOR, "koef": q}}}, maks_signalov=m)
    if ok:
        zagruzka(**kw)
    else:
        with pytest.raises(variant.VariantOshibka):
            zagruzka(**kw)


def test_tormoz_s_posle_predel_uchityvaet_oba_mnozhitelya():
    zagruzka(**ves(posle=POSLE))
    with pytest.raises(variant.VariantOshibka):
        zagruzka(pr_kw={"ves": {"mnozhitel": 2.0, "posle": {**POSLE, "koef": 1.5}, "tormoz": {**TOR, "koef": 1.5}}}, **BAZA)       # 2 · 1,5 · 1,5 · 5 = 22,5 > 17


@pytest.mark.parametrize("pole", [{"po_sile": {"maks": 2.0}}, {"storony": {"dlinnye": 1.0, "korotkie": 1.0}}, {"na_den": {"byudzhet": 5, "predel": 2}}], ids=lambda k: ",".join(k))
def test_tormoz_s_drugim_vesom_oshibka(pole):
    with pytest.raises(variant.VariantOshibka):
        zagruzka(**ves(**pole))


@pytest.mark.parametrize("kw", [{"cel2": {"dolya": 0.5, "cel": 1.0}}, {"dolya_oborota": E53.DOLYA}] + DRUGIE, ids=lambda k: ",".join(k))
def test_tormoz_pri_drugih_polyah_bloka_oshibka(kw):
    zagruzka(**kw)
    with pytest.raises(variant.VariantOshibka):
        zagruzka(**{**ves(), **kw})


def test_tormoz_pri_blokah_polosa_chas_polosa_den_oshibka():
    """У блоков K54 свой счёт без веса по дням: тормоз там не определён (иначе молча не действовал бы)."""
    import kontr_pr_k54 as T54
    for imya, blok in (("polosa_chas", T54.blok_chas(okno=5, kd=2.0, maks=3)), ("polosa_den", T54.blok_den(okno=5, kd=2.0, dnej=5, maks=3))):
        T54.variant_(imya, blok, pr_kw={"ves": {"mnozhitel": 2.0}})                             # контроль: `mnozhitel` рядом с блоком загружается
        with pytest.raises(variant.VariantOshibka):
            T54.variant_(imya, blok, pr_kw={"ves": {"mnozhitel": 2.0, "tormoz": TOR}})


def test_tormoz_vmeste_s_baznymi_polyami_ar01():
    r = zagruzka(**ves(posle=POSLE, mnozhitel=2.6), porog_storon=PS, zapret_korotkih=True, zapas_do_celi=0.3, ili=ILI)
    assert r.ves.tormoz.prosadka == 2.0 and r.ves.posle.dnej == 2 and r.razryv_otkr.zapas_do_celi == 0.3
    zagruzka(**ves(po_sigme={"okno": 20, "znak": "obratno", "predel": 1.5}))


# ---- otrasl_odin ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_otrasl_odin_gruzitsya():
    o = zagruzka(otrasl_odin=OD).razryv_otkr.otrasl_odin
    assert (o.gruppy, o.porog, o.rezhim) == ("otrasli", 1.0, "odin")
    assert zagruzka(otrasl_odin={**OD, "rezhim": "vmeste", "porog": 1}).razryv_otkr.otrasl_odin.porog == 1.0


@pytest.mark.parametrize("kw", [{"gruppy": "net_takogo"}, {"gruppy": ""}, {"gruppy": None}, {"gruppy": 1}, {"gruppy": "../otrasli"}, {"porog": 0}, {"porog": -1.0}, {"porog": float("nan")}, {"porog": float("inf")},
                                {"porog": "1"}, {"porog": True}, {"porog": None}, {"rezhim": "odin "}, {"rezhim": "Odin"}, {"rezhim": None}, {"rezhim": 1}, {"lishnee": 1}])
def test_otrasl_odin_nedopustimye_znacheniya(kw):
    oshibka(otrasl_odin={**OD, **kw})


@pytest.mark.parametrize("ubrat", ["gruppy", "porog", "rezhim"])
def test_otrasl_odin_obyazatelnye_klyuchi(ubrat):
    oshibka(otrasl_odin={k: v for k, v in OD.items() if k != ubrat})
    oshibka(otrasl_odin={})


@pytest.mark.parametrize("kw", DRUGIE, ids=lambda k: ",".join(k))
def test_otrasl_odin_pri_drugih_polyah_bloka_oshibka(kw):
    zagruzka(**kw)
    oshibka(otrasl_odin=OD, **kw)


# ---- vchera_obem ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_vchera_obem_gruzitsya():
    o = zagruzka(vchera_obem=VO).razryv_otkr.vchera_obem
    assert (o.okno, o.maks, o.min) == (20, 1.5, None)
    o = zagruzka(vchera_obem={"okno": 5, "min": 2}).razryv_otkr.vchera_obem
    assert (o.okno, o.maks, o.min) == (5, None, 2.0)
    zagruzka(vchera_obem={"okno": 250, "maks": 3})


@pytest.mark.parametrize("kw", [{"okno": 4}, {"okno": 251}, {"okno": 0}, {"okno": 20.5}, {"okno": True}, {"okno": "20"}, {"maks": 0}, {"maks": -1.0}, {"maks": float("nan")}, {"maks": float("inf")}, {"maks": "1.5"}, {"maks": True},
                                {"min": 1.5}, {"maks": None}, {"lishnee": 1}])
def test_vchera_obem_nedopustimye_znacheniya(kw):
    oshibka(vchera_obem={**VO, **kw})


def test_vchera_obem_maks_i_min_vmeste_oshibka_i_nichego_tozhe():
    oshibka(vchera_obem={"okno": 20, "maks": 1.5, "min": 1.0})
    oshibka(vchera_obem={"okno": 20})
    oshibka(vchera_obem={"maks": 1.5})
    oshibka(vchera_obem={})


@pytest.mark.parametrize("kw", DRUGIE, ids=lambda k: ",".join(k))
def test_vchera_obem_pri_drugih_polyah_bloka_oshibka(kw):
    zagruzka(**kw)
    oshibka(vchera_obem=VO, **kw)


# ---- совместимость с базой AR01 и между собой -------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("pole", [{"otrasl_odin": OD}, {"vchera_obem": VO}, {"otrasl_odin": OD, "vchera_obem": VO}], ids=lambda k: ",".join(k))
def test_otbory_vmeste_s_bazoj_ar01(pole):
    r = zagruzka(pr_kw={"ves": {"mnozhitel": 2.6, "posle": POSLE, "tormoz": TOR}}, maks_signalov=5, porog_storon=PS, zapret_korotkih=True, zapas_do_celi=0.3, ili=ILI, **pole)
    assert r.razryv_otkr.zapas_do_celi == 0.3 and r.ves.tormoz is not None
    for k, v in pole.items():
        assert getattr(r.razryv_otkr, k) is not None
