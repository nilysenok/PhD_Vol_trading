"""K60: ошибки загрузки `razryv_otkr.sklonnost`, `bez_bumag`, `filtr_korotkih` (значения, обязательные ключи, лишние ключи, несовместимость с прочими необязательными полями блока и весами);
допустимые сочетания: `ves.mnozhitel`, `ves.posle`, `zapas_do_celi`, `porog_storon`, `zapret_korotkih`, `ili`, `maks_signalov` (база круга AR01), `ves.tormoz`, `otrasl_odin`, `vchera_obem` и новые поля между собой."""
import pytest

import kontr_pr_k53 as H
import test_kontr_pr_k53_oshibki as E53
import test_kontr_pr_k59_oshibki as E59
from moex_volatility.kontr.pravila import shirota, variant

PS, ILI = E53.PS, E53.ILI
DRUGIE = [k for k in E53.DRUGIE if "filtr_dlinnyh" not in k]                   # `filtr_dlinnyh` у `filtr_korotkih` допустим
SK = {"okno": 250, "maks": -0.05}
FK = {"vid": "trend", "okno": 50, "znak": "nizhe"}
BB = ["MTLR", "OGKB"]
POSLE, TOR, OD, VO = E59.POSLE, E59.TOR, E59.OD, E59.VO
AR01 = dict(porog_storon=PS, zapret_korotkih=True, zapas_do_celi=0.3, ili=ILI, maks_signalov=5)


def zagruzka(**kw):
    return H.pravila_s(okno=5, porog=1.5, **kw)


def oshibka(**kw):
    with pytest.raises(variant.VariantOshibka):
        zagruzka(**kw)


def test_polya_gruzyatsya():
    r = zagruzka(sklonnost=SK, bez_bumag=BB, filtr_korotkih=FK).razryv_otkr
    assert (r.sklonnost.okno, r.sklonnost.maks) == (250, -0.05) and r.bez_bumag == ("MTLR", "OGKB")
    assert (r.filtr_korotkih.vid, r.filtr_korotkih.okno, r.filtr_korotkih.znak) == ("trend", 50, "nizhe")
    assert zagruzka(sklonnost={"okno": 20, "maks": 0}).razryv_otkr.sklonnost.maks == 0.0


# ---- sklonnost -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kw", [{"okno": 19}, {"okno": 1001}, {"okno": 0}, {"okno": 250.5}, {"okno": True}, {"okno": "250"}, {"okno": None}, {"maks": 1.01}, {"maks": -1.01}, {"maks": float("nan")}, {"maks": float("inf")},
                                {"maks": "0"}, {"maks": True}, {"maks": None}, {"lishnee": 1}])
def test_sklonnost_nedopustimye_znacheniya(kw):
    oshibka(sklonnost={**SK, **kw})


@pytest.mark.parametrize("ubrat", ["okno", "maks"])
def test_sklonnost_obyazatelnye_klyuchi(ubrat):
    oshibka(sklonnost={k: v for k, v in SK.items() if k != ubrat})
    oshibka(sklonnost={})


def test_sklonnost_granicy_dopustimy():
    for kw in ({"okno": 20}, {"okno": 1000}, {"maks": 1.0}, {"maks": -1.0}):
        zagruzka(sklonnost={**SK, **kw})


# ---- bez_bumag -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("spisok", [[], ["XXXX"], ["AFLT", "XXXX"], ["aflt"], ["AFLT", "AFLT"], [1], [None], ["AFLT", None], [["AFLT"]], "AFLT", {"AFLT": 1}, 5, True])
def test_bez_bumag_nedopustimoe(spisok):
    """Пустой список — ошибка (поведение «никого» — `null`); неизвестный тикер, повтор, не строка, не список — ошибка."""
    oshibka(bez_bumag=spisok)


def test_bez_bumag_lyuboj_iz_17_i_ves_sostav():
    zagruzka(bez_bumag=list(shirota.BUMAGI))
    for t in shirota.BUMAGI:
        assert zagruzka(bez_bumag=[t]).razryv_otkr.bez_bumag == (t,)


# ---- filtr_korotkih ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kw", [{"vid": "net"}, {"vid": "Trend"}, {"vid": None}, {"vid": 1}, {"okno": 4}, {"okno": 251}, {"okno": 50.5}, {"okno": True}, {"okno": "50"}, {"okno": None}, {"znak": "Nizhe"}, {"znak": "ravno"},
                                {"znak": None}, {"znak": 1}, {"lishnee": 1}])
def test_filtr_korotkih_nedopustimye_znacheniya(kw):
    oshibka(filtr_korotkih={**FK, **kw})


@pytest.mark.parametrize("ubrat", ["vid", "okno", "znak"])
def test_filtr_korotkih_obyazatelnye_klyuchi(ubrat):
    oshibka(filtr_korotkih={k: v for k, v in FK.items() if k != ubrat})
    oshibka(filtr_korotkih={})


def test_filtr_korotkih_znacheniya_dopustimy():
    for vid in ("trend", "rynok"):
        for znak in ("nizhe", "vyshe"):
            for okno in (5, 250):
                zagruzka(filtr_korotkih={"vid": vid, "okno": okno, "znak": znak})


# ---- общее ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("pole", [{"sklonnost": SK}, {"bez_bumag": BB}, {"filtr_korotkih": FK}], ids=lambda k: ",".join(k))
@pytest.mark.parametrize("kw", DRUGIE, ids=lambda k: ",".join(k))
def test_pole_pri_drugih_polyah_bloka_oshibka(pole, kw):
    zagruzka(**kw)
    oshibka(**pole, **kw)


def test_filtr_korotkih_vmeste_s_filtr_dlinnyh_dopustimo():
    r = zagruzka(filtr_korotkih=FK, filtr_dlinnyh={"vid": "rynok", "okno": 20}).razryv_otkr
    assert r.filtr_dlinnyh.vid == "rynok" and r.filtr_korotkih.znak == "nizhe"
    oshibka(sklonnost=SK, filtr_dlinnyh={"vid": "rynok", "okno": 20})              # у остальных новых полей `filtr_dlinnyh` не допустим


@pytest.mark.parametrize("pole", [{"sklonnost": SK}, {"bez_bumag": BB}, {"filtr_korotkih": FK}], ids=lambda k: ",".join(k))
@pytest.mark.parametrize("pr_kw", [{"ves": {"mnozhitel": 2.0, "po_sile": {"maks": 2.0}}}, {"ves": {"mnozhitel": 2.0, "storony": {"dlinnye": 1.0, "korotkie": 1.0}}}], ids=["po_sile", "storony"])
def test_pole_pri_ves_po_sile_ili_storony_oshibka(pole, pr_kw):
    oshibka(pr_kw=pr_kw, **pole)


@pytest.mark.parametrize("sila", ["polosa", "polosa_razryva", "polosa_10m", "diapazon", "vchera_z", "vchera_polosa"])
@pytest.mark.parametrize("pole", [{"sklonnost": SK}, {"bez_bumag": BB}, {"filtr_korotkih": FK}], ids=lambda k: ",".join(k))
def test_pole_pri_sile_ne_iz_dopustimyh_oshibka(pole, sila):
    oshibka(sila=sila, **pole)


@pytest.mark.parametrize("pole", [{"sklonnost": SK}, {"bez_bumag": BB}, {"filtr_korotkih": FK}, {"sklonnost": SK, "bez_bumag": BB, "filtr_korotkih": FK}], ids=lambda k: ",".join(k))
def test_polya_vmeste_s_bazoj_ar01_i_s_polyami_k59(pole):
    r = zagruzka(pr_kw={"ves": {"mnozhitel": 2.6, "posle": POSLE, "tormoz": TOR}}, otrasl_odin=OD, vchera_obem=VO, **AR01, **pole)
    assert r.razryv_otkr.zapas_do_celi == 0.3 and r.ves.posle.dnej == 2 and r.ves.tormoz is not None
    for k in pole:
        assert getattr(r.razryv_otkr, k) is not None
