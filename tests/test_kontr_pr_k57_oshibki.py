"""K57: ошибки загрузки `ves.po_sigme` (значения, обязательные ключи, предел 17 с учётом `posle`), `razryv_otkr.otbor_po_itogu`, `razryv_otkr.pauza_bumagi` (значения, взаимное исключение, прочие необязательные поля блока);
допустимые сочетания: `ves.mnozhitel`, `ves.posle`, `zapas_do_celi`, `porog_storon`, `zapret_korotkih`, `ili`, `maks_signalov`."""
import pytest

import kontr_pr_k28 as K
import kontr_pr_k53 as H
import test_kontr_pr_k53_oshibki as E53
from moex_volatility.kontr.pravila import variant

ILI, PS = E53.ILI, E53.PS
PO = {"okno": 20, "znak": "obratno", "predel": 1.3}
POSLE = {"ishod": "ubytok", "dnej": 2, "koef": 0.5}
CEL2 = {"dolya": 0.5, "cel": 1.0}
NA = {"byudzhet": 5.0, "predel": 3.0}
OT = {"min_sdelok": 2}


def zagruzka(**kw):
    return H.pravila_s(okno=5, porog=1.5, **kw)


def s_po(po=PO, mnozhitel=1.0, **kw):
    return zagruzka(pr_kw={"ves": {"mnozhitel": mnozhitel, "po_sigme": po}}, **kw)


def oshibka(f, *a, **kw):
    with pytest.raises(variant.VariantOshibka):
        f(*a, **kw)


# ---- ves.po_sigme ----------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_po_sigme_gruzitsya_i_granica_17():
    p = s_po()
    assert p.ves.po_sigme.okno == 20 and p.ves.po_sigme.znak == "obratno" and p.ves.po_sigme.predel == 1.3 and p.ves.mnozhitel == 1.0
    assert s_po({**PO, "znak": "pryamo"}).ves.po_sigme.znak == "pryamo"
    s_po(mnozhitel=2.6, po=PO)                                                                          # 2,6 · 1,3 · 5 = 16,9
    s_po(mnozhitel=3.4, po={**PO, "predel": 1.0})                                                       # ровно 17
    oshibka(s_po, mnozhitel=2.7, po=PO)                                                                  # 17,55 > 17
    oshibka(s_po, mnozhitel=3.5, po={**PO, "predel": 1.0})
    zagruzka(pr_kw={"ves": {"po_sigme": PO}})                                                           # ключ mnozhitel можно опустить (1)


@pytest.mark.parametrize("po", [{"okno": 4, "znak": "obratno", "predel": 1.3}, {"okno": 251, "znak": "obratno", "predel": 1.3}, {"okno": 20.5, "znak": "obratno", "predel": 1.3},
                                {"okno": True, "znak": "obratno", "predel": 1.3}, {"okno": "20", "znak": "obratno", "predel": 1.3}, {"okno": 20, "znak": "obratnо", "predel": 1.3},
                                {"okno": 20, "znak": "", "predel": 1.3}, {"okno": 20, "znak": None, "predel": 1.3}, {"okno": 20, "znak": "obratno", "predel": 0},
                                {"okno": 20, "znak": "obratno", "predel": -1}, {"okno": 20, "znak": "obratno", "predel": float("nan")}, {"okno": 20, "znak": "obratno", "predel": float("inf")},
                                {"okno": 20, "znak": "obratno", "predel": "1.3"}, {"okno": 20, "znak": "obratno", "predel": True}, {"znak": "obratno", "predel": 1.3}, {"okno": 20, "predel": 1.3},
                                {"okno": 20, "znak": "obratno"}, {**PO, "lishnee": 1}, {}])
def test_po_sigme_nedopustimye_znacheniya(po):
    oshibka(s_po, po)


def test_po_sigme_granicy_okna_dopustimy():
    s_po({**PO, "okno": 5}), s_po({**PO, "okno": 250})


def test_po_sigme_trebuet_maks_signalov_i_mnozhitel_ne_menshe_1():
    oshibka(s_po, maks_signalov=None)
    oshibka(zagruzka, pr_kw={"ves": {"mnozhitel": 0.5, "po_sigme": PO}})


@pytest.mark.parametrize("ves", [{"po_sigme": PO, "po_sile": {"maks": 2.0}}, {"po_sigme": PO, "storony": {"dlinnye": 0.5, "korotkie": 1.5}}, {"po_sigme": PO, "na_den": NA}])
def test_po_sigme_vmeste_s_drugimi_vesami_oshibka(ves):
    oshibka(zagruzka, pr_kw={"ves": ves})


@pytest.mark.parametrize("kw", E53.DRUGIE + [{"cel2": CEL2}, {"dolya_oborota": E53.DOLYA}], ids=lambda k: ",".join(k))
def test_po_sigme_pri_drugih_polyah_bloka_oshibka(kw):
    oshibka(s_po, **kw)


def test_po_sigme_tolko_pri_bloke_razryv_otkr():
    oshibka(K.variant_, K.pravila_d("nochnoj", K.nj(), ves={"po_sigme": PO}))


def test_po_sigme_s_posle_predel_17_uchityvaet_koef():
    p = zagruzka(pr_kw={"ves": {"mnozhitel": 2.0, "po_sigme": PO, "posle": POSLE}})                     # 2 · 1,3 · max(1, 0,5) · 5 = 13
    assert p.ves.posle.koef == 0.5 and p.ves.po_sigme.predel == 1.3
    zagruzka(pr_kw={"ves": {"mnozhitel": 2.0, "po_sigme": {**PO, "predel": 1.0}, "posle": {**POSLE, "koef": 1.7}}})             # 2 · 1 · 1,7 · 5 = 17
    oshibka(zagruzka, pr_kw={"ves": {"mnozhitel": 2.0, "po_sigme": PO, "posle": {**POSLE, "koef": 1.7}}})                        # 2 · 1,3 · 1,7 · 5 = 22,1
    oshibka(zagruzka, pr_kw={"ves": {"mnozhitel": 2.0, "po_sigme": PO, "posle": {**POSLE, "koef": 0}}})                          # posle сам проверяется


def test_po_sigme_dopustimye_sochetaniya():
    s_po(mnozhitel=2.5, zapret_korotkih=True, porog_storon=PS, zapas_do_celi=0.3, b1={"ili": ILI}, maks_signalov=5)
    s_po(porog_storon=PS, ili={**ILI, "porog_storon": PS}, b2={"ili": None})
    s_po(cel=None)                                                                                      # цель блока для po_sigme не нужна
    zagruzka(pr_kw={"ves": {"mnozhitel": 2.5, "po_sigme": PO, "posle": POSLE}}, zapret_korotkih=True, porog_storon=PS, zapas_do_celi=0.3, b1={"ili": ILI})


# ---- otbor_po_itogu и pauza_bumagi ------------------------------------------------------------------------------------------------------------------------------------------------------
def test_otbor_i_pauza_gruzyatsya_granicy_dopustimy():
    assert zagruzka(otbor_po_itogu=OT).razryv_otkr.otbor_po_itogu.min_sdelok == 2 and zagruzka(pauza_bumagi=5).razryv_otkr.pauza_bumagi == 5
    for m in (1, 1000):
        zagruzka(otbor_po_itogu={"min_sdelok": m})
    for k in (1, 250):
        zagruzka(pauza_bumagi=k)


@pytest.mark.parametrize("ot", [{"min_sdelok": 0}, {"min_sdelok": -1}, {"min_sdelok": 1001}, {"min_sdelok": 2.5}, {"min_sdelok": True}, {"min_sdelok": "2"}, {"min_sdelok": None}, {"min_sdelok": float("nan")},
                                {}, {"min_sdelok": 2, "lishnee": 1}, 2, "2", True])
def test_otbor_nedopustimye_znacheniya(ot):
    oshibka(zagruzka, otbor_po_itogu=ot)


@pytest.mark.parametrize("k", [0, -1, 251, 2.5, True, "2", float("nan")])
def test_pauza_nedopustimye_znacheniya(k):
    oshibka(zagruzka, pauza_bumagi=k)


def test_otbor_i_pauza_drug_druga_isklyuchayut():
    oshibka(zagruzka, otbor_po_itogu=OT, pauza_bumagi=2)


@pytest.mark.parametrize("pole", [{"otbor_po_itogu": OT}, {"pauza_bumagi": 2}], ids=["otbor", "pauza"])
class TestPolya:
    @pytest.mark.parametrize("kw", E53.DRUGIE + [{"cel2": CEL2}, {"dolya_oborota": E53.DOLYA}], ids=lambda k: ",".join(k))
    def test_pri_drugih_polyah_bloka_oshibka(self, pole, kw):
        zagruzka(**kw)
        oshibka(zagruzka, **kw, **pole)

    @pytest.mark.parametrize("ves", [{"po_sile": {"maks": 2.0}}, {"storony": {"dlinnye": 0.5, "korotkie": 1.5}}, {"na_den": NA}])
    def test_pri_ves_po_sile_storony_na_den_oshibka(self, pole, ves):
        oshibka(zagruzka, pr_kw={"ves": ves}, **pole)

    @pytest.mark.parametrize("b1", [{"maks": 3.0}, {"otn_10": True}, {"stop": 0.5}], ids=lambda k: ",".join(k))
    def test_pri_maks_otn_10_stop_oshibka(self, pole, b1):
        zagruzka(b1=b1)
        oshibka(zagruzka, b1=b1, **pole)

    def test_dopustimye_sochetaniya(self, pole):
        zagruzka(zapret_korotkih=True, porog_storon=PS, zapas_do_celi=0.3, b1={"ili": ILI}, maks_signalov=5, **pole)
        zagruzka(pr_kw={"ves": {"mnozhitel": 2.5}}, maks_signalov=5, **pole)
        zagruzka(pr_kw={"ves": {"mnozhitel": 2.5, "posle": POSLE}}, maks_signalov=5, **pole)
        zagruzka(pr_kw={"ves": {"mnozhitel": 2.5, "po_sigme": PO}}, maks_signalov=5, **pole)
        zagruzka(pr_kw={"ves": {"mnozhitel": 2.0, "po_sigme": PO, "posle": POSLE}}, zapas_do_celi=0.3, **pole)
        zagruzka(maks_signalov=None, **pole)
        zagruzka(porog_storon=PS, ili={**ILI, "porog_storon": PS}, b2={"ili": None}, **pole)
