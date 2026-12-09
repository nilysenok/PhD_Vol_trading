"""K55: ошибки загрузки `rynok_bar1`, `pered`, `zapas_do_celi` (значения — в файлах полей), несовместимость с прочими необязательными полями блока и `ves.po_sile`, `ves.storony`, допустимые сочетания
(`porog_storon`, `zapret_korotkih`, `ili`, `ves.mnozhitel`, `maks_signalov`, `cel`, `vyhod_vremya`, между собой)."""
import pytest

import kontr_pr_k28 as K
import kontr_pr_k55 as H
import test_kontr_pr_k53_oshibki as E53
from moex_volatility.kontr.pravila import variant

ILI, PS = E53.ILI, E53.PS
POLYA = {"rynok_bar1": "protiv", "pered": {"vid": "dvizhenie", "dnej": 5, "znak": "po", "porog": 0.5}, "zapas_do_celi": 0.5}


def zagruzka(**kw):
    return H.T49.pravila(okno=5, porog=1.5, **kw)


def hesh_s(**kw):
    b1 = H.T49.blok(**kw)
    b2 = {**b1, "sila": "polosa_doh", "porog": 1.0}
    return variant.hesh(K.variant_(K.pravila_d("razryv_otkr", b1, "obe"), K.pravila_d("razryv_otkr", b2, "obe")))


@pytest.mark.parametrize("kw", [k for k in E53.DRUGIE if "stop" not in k], ids=lambda k: ",".join(k))
@pytest.mark.parametrize("pole", sorted(POLYA))
def test_pole_pri_drugih_polyah_bloka_oshibka(pole, kw):
    zagruzka(**kw)                                                                                  # контроль: само по себе другое поле загружается
    with pytest.raises(variant.VariantOshibka):
        zagruzka(**kw, **{pole: POLYA[pole]})


def test_zapas_do_celi_so_stop_zagruzhaetsya_i_hesh_otlichaetsya():
    """K63: `stop` с `zapas_do_celi` больше не ошибка (с `rynok_bar1`, `pered` по-прежнему — см. ниже); хэш отличается от варианта без `stop`."""
    assert zagruzka(stop=0.5, zapas_do_celi=0.5).razryv_otkr.zapas_do_celi == 0.5
    assert hesh_s(stop=0.5, zapas_do_celi=0.5) != hesh_s(zapas_do_celi=0.5)


@pytest.mark.parametrize("pole", sorted(POLYA))
def test_pole_pri_maks_i_stop_oshibka(pole):
    for kw in ({"maks": 3.0}, {"stop": 0.5}, {"otn_10": True}, {"vnutri": 0.5}):
        if pole == "zapas_do_celi" and "stop" in kw:
            continue                                                                                # K63: разрешено, см. test_zapas_do_celi_so_stop_...
        with pytest.raises(variant.VariantOshibka):
            H.T49.pravila(okno=5, porog=1.5, **kw, **{pole: POLYA[pole]})


@pytest.mark.parametrize("pr_kw", [{"ves": {"po_sile": {"maks": 2.0}}}, {"ves": {"storony": {"dlinnye": 0.5, "korotkie": 1.5}}}])
@pytest.mark.parametrize("pole", sorted(POLYA))
def test_pole_pri_ves_po_sile_ili_storony_oshibka(pole, pr_kw):
    zagruzka(pr_kw=pr_kw)
    with pytest.raises(variant.VariantOshibka):
        zagruzka(pr_kw=pr_kw, **{pole: POLYA[pole]})


@pytest.mark.parametrize("pole", sorted(POLYA))
def test_pole_pri_sile_ne_iz_dopustimyh_oshibka(pole):
    for b1, b2 in (({"sila": "diapazon", "porog": 0.0}, {}), ({"sila": "vchera_z"}, {}), ({}, {"sila": "polosa"}), ({}, {"sila": "polosa_10m"})):
        H.H.pravila_s(b1=b1, b2=b2, okno=5, porog=1.5)                                              # контроль: сила сама по себе загружается
        with pytest.raises(variant.VariantOshibka):
            H.H.pravila_s(b1=b1, b2=b2, okno=5, porog=1.5, **{pole: POLYA[pole]})


@pytest.mark.parametrize("pole", sorted(POLYA))
def test_dopustimye_sochetaniya(pole):
    for kw in ({"porog_storon": PS}, {"zapret_korotkih": True}, {"ili": ILI}, {"ili": {**ILI, "porog_storon": PS}, "porog_storon": PS}, {"vyhod_vremya": "15:00"}, {"maks_signalov": 1}, {"cel": 0.3}):
        assert getattr(zagruzka(**kw, **{pole: POLYA[pole]}).razryv_otkr, pole) is not None
    assert zagruzka(pr_kw={"ves": {"mnozhitel": 2.5}}, **{pole: POLYA[pole]}).ves.mnozhitel == 2.5
    for sila in ("atr", "z_mad"):
        assert H.T49.pravila(okno=5, porog=1.5, s1={"sila": sila}, **{pole: POLYA[pole]}).razryv_otkr.sila == sila


def test_tri_polya_vmeste_i_s_polyami_kruga_36():
    assert all(getattr(zagruzka(**POLYA).razryv_otkr, k) is not None for k in POLYA)
    for pole, znach in (("dolya_oborota", {"kapital_mln": 10, "dolya": 0.25}), ("za_diapazon", "obe")):
        assert getattr(zagruzka(**POLYA, **{pole: znach}).razryv_otkr, pole) is not None


@pytest.mark.parametrize("vid", ["", "PROTIV", "against", "net", True, 1, 0.5, ["protiv"]])
def test_rynok_bar1_znacheniya(vid):
    with pytest.raises(variant.VariantOshibka):
        zagruzka(rynok_bar1=vid)


@pytest.mark.parametrize("vid", ["protiv", "po", "otn_protiv"])
def test_rynok_bar1_dopustimye_znacheniya(vid):
    assert zagruzka(rynok_bar1=vid).razryv_otkr.rynok_bar1 == vid


def test_zapas_do_celi_trebuet_cel_bloka():
    with pytest.raises(variant.VariantOshibka):
        zagruzka(cel=None, zapas_do_celi=0.5)
    assert zagruzka(zapas_do_celi=0.5).razryv_otkr.zapas_do_celi == 0.5
