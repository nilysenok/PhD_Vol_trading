"""K58: ошибки загрузки `razryv_otkr.porog_sigma`, `ili` с `sila = kvantil`, `razryv_otkr.cel_sigma` (значения, обязательные ключи, лишние ключи, взаимное исключение, прочие необязательные поля блока);
допустимые сочетания: `ves.mnozhitel`, `ves.posle`, `ves.po_sigme`, `zapas_do_celi`, `porog_storon`, `zapret_korotkih`, `ili`, `maks_signalov` (база круга AR01)."""
import pytest

import kontr_pr_k53 as H
import test_kontr_pr_k53_oshibki as E53
from moex_volatility.kontr.pravila import variant

PS = E53.PS
ILI = E53.ILI
PSIG = {"klass": "vysokaya", "dlinnye": 2.25, "korotkie": 1.75}
KV = {"sila": "kvantil", "okno": 500, "porog_storon": {"dlinnye": 0.99, "korotkie": 0.98}}
CSIG = {"klass": "vysokaya", "cel": 0.75}
POSLE = {"ishod": "ubytok", "dnej": 2, "koef": 0.5}
VES = {"mnozhitel": 2.6, "posle": POSLE}
DRUGIE = E53.DRUGIE


def zagruzka(**kw):
    return H.pravila_s(okno=5, porog=1.5, **kw)


def oshibka(**kw):
    with pytest.raises(variant.VariantOshibka):
        zagruzka(**kw)


# ---- porog_sigma ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_porog_sigma_gruzitsya():
    r = zagruzka(porog_storon=PS, porog_sigma=PSIG).razryv_otkr
    assert (r.porog_sigma.klass, r.porog_sigma.dlinnye, r.porog_sigma.korotkie) == ("vysokaya", 2.25, 1.75)
    assert zagruzka(porog_storon=PS, porog_sigma={**PSIG, "klass": "nizkaya"}).razryv_otkr.porog_sigma.klass == "nizkaya"


@pytest.mark.parametrize("kw", [{"klass": "vysoko"}, {"klass": ""}, {"klass": None}, {"klass": 1}, {"klass": "Vysokaya"}, {"dlinnye": 0}, {"dlinnye": -1.0}, {"dlinnye": float("nan")}, {"dlinnye": float("inf")},
                                {"korotkie": 0}, {"korotkie": -0.5}, {"korotkie": float("nan")}, {"dlinnye": "2"}, {"dlinnye": True}, {"korotkie": None}, {"lishnee": 1}])
def test_porog_sigma_nedopustimye_znacheniya(kw):
    oshibka(porog_storon=PS, porog_sigma={**PSIG, **kw})


@pytest.mark.parametrize("ubrat", ["klass", "dlinnye", "korotkie"])
def test_porog_sigma_obyazatelnye_klyuchi(ubrat):
    oshibka(porog_storon=PS, porog_sigma={k: v for k, v in PSIG.items() if k != ubrat})
    oshibka(porog_storon=PS, porog_sigma={})


def test_porog_sigma_trebuet_porog_storon():
    oshibka(porog_sigma=PSIG)
    zagruzka(porog_storon=PS, porog_sigma=PSIG)


def test_porog_sigma_s_ili_bez_svoih_porogov_dopustimo_a_s_kvantil_net():
    zagruzka(porog_storon=PS, porog_sigma=PSIG, ili=ILI)
    oshibka(porog_storon=PS, porog_sigma=PSIG, ili=KV)
    oshibka(porog_storon=PS, porog_sigma=PSIG, ili={**ILI, "porog_storon": {"dlinnye": 2.0, "korotkie": 2.0}})


@pytest.mark.parametrize("kw", DRUGIE, ids=lambda k: ",".join(k))
def test_porog_sigma_pri_drugih_polyah_bloka_oshibka(kw):
    zagruzka(**kw)
    oshibka(porog_storon=PS, porog_sigma=PSIG, **kw)


def test_porog_sigma_pri_maks_i_porog_likvid_oshibka():
    oshibka(porog_storon=PS, porog_sigma=PSIG, maks=4.0)
    oshibka(porog_storon=PS, porog_sigma=PSIG, porog_likvid={"okno": 60, "luchshie": 8, "dlinnye": 1.5, "korotkie": 1.5})


# ---- kvantil ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_kvantil_gruzitsya_s_porog_storon():
    i = zagruzka(porog_storon=PS, ili=KV).razryv_otkr.ili
    assert (i.sila, i.okno, i.porog_storon.dlinnye, i.porog_storon.korotkie) == ("kvantil", 500, 0.99, 0.98)
    zagruzka(porog_storon=PS, ili={**KV, "okno": 5}), zagruzka(porog_storon=PS, ili={**KV, "okno": 1000})


@pytest.mark.parametrize("kw", [{"okno": 4}, {"okno": 1001}, {"okno": 0}, {"okno": -500}, {"okno": 500.5}, {"okno": True}, {"okno": "500"}, {"sila": "kvantl"},
                                {"porog_storon": {"dlinnye": 1.0, "korotkie": 0.98}}, {"porog_storon": {"dlinnye": 0.99, "korotkie": 1.5}}, {"porog_storon": {"dlinnye": 0.0, "korotkie": 0.98}},
                                {"porog_storon": {"dlinnye": -0.1, "korotkie": 0.98}}, {"porog_storon": {"dlinnye": float("nan"), "korotkie": 0.98}}, {"porog_storon": {"dlinnye": 0.99}},
                                {"porog_storon": {"korotkie": 0.98}}, {"porog_storon": {"dlinnye": 0.99, "korotkie": 0.98, "lishnee": 1}}, {"porog_storon": None}, {"porog": 0}])
def test_kvantil_nedopustimye_znacheniya(kw):
    oshibka(porog_storon=PS, ili={**KV, **kw})


def test_kvantil_bez_porog_storon_bloka_oshibka():
    oshibka(ili=KV)                                                                                     # `ili.porog_storon` требует `porog_storon` блока


def test_kvantil_ne_mozhet_byt_osnovnym_usloviem():
    oshibka(sila="kvantil", porog_storon=PS)
    oshibka(sila="kvantil")
    oshibka(porog_storon=PS, sila="kvantil", ili=KV)


def test_kvantil_pri_maks_oshibka():
    oshibka(porog_storon=PS, ili=KV, maks=4.0)


def test_staroe_ili_okno_i_sila_po_prezhnemu():
    zagruzka(ili=ILI)
    oshibka(ili={**ILI, "okno": 251})
    oshibka(ili={**ILI, "okno": 4})
    oshibka(ili={**ILI, "sila": "kvantil"})                                                               # kvantil без `porog_storon` — ошибка


# ---- cel_sigma --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_cel_sigma_gruzitsya():
    r = zagruzka(cel_sigma=CSIG).razryv_otkr
    assert (r.cel_sigma.klass, r.cel_sigma.cel) == ("vysokaya", 0.75)
    assert zagruzka(cel_sigma={"klass": "nizkaya", "cel": 1}).razryv_otkr.cel_sigma.cel == 1.0


@pytest.mark.parametrize("kw", [{"klass": "x"}, {"klass": None}, {"cel": 0}, {"cel": -0.1}, {"cel": 1.01}, {"cel": float("nan")}, {"cel": float("inf")}, {"cel": "0.5"}, {"cel": True}, {"cel": None}, {"lishnee": 1}])
def test_cel_sigma_nedopustimye_znacheniya(kw):
    oshibka(cel_sigma={**CSIG, **kw})


@pytest.mark.parametrize("ubrat", ["klass", "cel"])
def test_cel_sigma_obyazatelnye_klyuchi(ubrat):
    oshibka(cel_sigma={k: v for k, v in CSIG.items() if k != ubrat})
    oshibka(cel_sigma={})


def test_cel_sigma_trebuet_cel_bloka():
    oshibka(cel=None, cel_sigma=CSIG)
    zagruzka(cel_sigma=CSIG)


@pytest.mark.parametrize("kw", [{"cel2": {"dolya": 0.5, "cel": 1.0}}, {"cel_storon": {"dlinnye": 0.5, "korotkie": 0.75}}, {"cel_posle": {"vremya": "10:50", "cel": 0.25}}], ids=lambda k: ",".join(k))
def test_cel_sigma_vmeste_s_cel2_cel_storon_cel_posle_oshibka(kw):
    zagruzka(**kw)
    oshibka(cel_sigma=CSIG, **kw)


@pytest.mark.parametrize("kw", [k for k in DRUGIE if "cel_posle" not in k and "cel_storon" not in k], ids=lambda k: ",".join(k))
def test_cel_sigma_pri_drugih_polyah_bloka_oshibka(kw):
    zagruzka(**kw)
    oshibka(cel_sigma=CSIG, **kw)


# ---- совместимость с базой AR01 -------------------------------------------------------------------------------------------------------------------------------------------------------------------------
BAZA = dict(porog_storon={"dlinnye": 2.5, "korotkie": 2.0}, zapret_korotkih=True, zapas_do_celi=0.3, maks_signalov=5, ili=ILI)


@pytest.mark.parametrize("pole", [{"porog_sigma": PSIG}, {"cel_sigma": CSIG}, {"porog_sigma": PSIG, "cel_sigma": CSIG}], ids=lambda k: ",".join(k))
def test_novye_polya_sovmestimy_s_bazoj_AR01(pole):
    p = zagruzka(pr_kw={"ves": VES}, **BAZA, **pole)
    assert p.ves.mnozhitel == 2.6 and p.ves.posle.dnej == 2 and p.razryv_otkr.zapas_do_celi == 0.3 and p.razryv_otkr.zapret_korotkih is True
    zagruzka(pr_kw={"ves": {"mnozhitel": 1.0, "po_sigme": {"okno": 20, "znak": "obratno", "predel": 1.3}}}, **BAZA, **pole)         # и с `ves.po_sigme`
    zagruzka(pr_kw={"ves": {"mnozhitel": 1.0, "po_sigme": {"okno": 20, "znak": "obratno", "predel": 1.3}, "posle": POSLE}}, **BAZA, **pole)


def test_kvantil_sovmestim_s_bazoj_AR01_i_cel_sigma():
    baza = {**BAZA, "ili": KV}
    p = zagruzka(pr_kw={"ves": VES}, **baza)
    assert p.razryv_otkr.ili.sila == "kvantil" and p.razryv_otkr.zapas_do_celi == 0.3
    zagruzka(pr_kw={"ves": VES}, cel_sigma=CSIG, **baza)
    oshibka(pr_kw={"ves": VES}, porog_sigma=PSIG, **baza)                                                # `porog_sigma` с `ili.porog_storon` — ошибка (толкование K58)
