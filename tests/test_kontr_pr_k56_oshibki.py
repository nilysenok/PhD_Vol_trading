"""K56: ошибки загрузки `ves.na_den` (B > 17, c > B, `mnozhitel` вместе с `na_den`, значения, обязательные ключи), `razryv_otkr.cel2` (x ≤ `cel`, доля вне (0, 1), нет `cel`), `ves.posle` (значения, нужны `mnozhitel` и `maks_signalov`,
предел 17 с учётом q); несовместимость с прочими необязательными полями блока и между собой; допустимые сочетания (`porog_storon`, `zapret_korotkih`, `ili`, `zapas_do_celi`, `maks_signalov`)."""
import pytest

import kontr_pr_k28 as K
import kontr_pr_k53 as H
import test_kontr_pr_k53_oshibki as E53
from moex_volatility.kontr.pravila import variant

ILI, PS = E53.ILI, E53.PS
NA = {"byudzhet": 5.0, "predel": 3.0}
CEL2 = {"dolya": 0.5, "cel": 1.0}
POSLE = {"ishod": "ubytok", "dnej": 1, "koef": 0.5}


def zagruzka(**kw):
    return H.pravila_s(okno=5, porog=1.5, **kw)


def s_na_den(na=NA, **kw):
    return zagruzka(pr_kw={"ves": {"na_den": na}}, **kw)


def s_posle(po=POSLE, mnozhitel=1.0, **kw):
    return zagruzka(pr_kw={"ves": {"mnozhitel": mnozhitel, "posle": po}}, **kw)


def oshibka(f, *a, **kw):
    with pytest.raises(variant.VariantOshibka):
        f(*a, **kw)


# ---- ves.na_den ----------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_na_den_gruzitsya_i_granicy_dopustimy():
    p = s_na_den()
    assert p.ves.na_den.byudzhet == 5.0 and p.ves.na_den.predel == 3.0 and p.ves.mnozhitel == 1.0
    s_na_den({"byudzhet": 17, "predel": 17}), s_na_den({"byudzhet": 17, "predel": 0.001}), s_na_den({"byudzhet": 5, "predel": 5})


@pytest.mark.parametrize("na", [{"byudzhet": 17.01, "predel": 3}, {"byudzhet": 18, "predel": 18}, {"byudzhet": 5, "predel": 5.01}, {"byudzhet": 0, "predel": 0}, {"byudzhet": -1, "predel": 1},
                                {"byudzhet": 5, "predel": 0}, {"byudzhet": 5, "predel": -1}, {"byudzhet": float("nan"), "predel": 3}, {"byudzhet": 5, "predel": float("nan")}, {"byudzhet": float("inf"), "predel": 3},
                                {"byudzhet": 5}, {"predel": 3}, {"byudzhet": 5, "predel": 3, "lishnee": 1}, {"byudzhet": "5", "predel": 3}, {"byudzhet": True, "predel": 1}, {}])
def test_na_den_nedopustimye_znacheniya(na):
    oshibka(s_na_den, na)


@pytest.mark.parametrize("m", [1.5, 2.5, 17.0])
def test_mnozhitel_vmeste_s_na_den_oshibka(m):
    oshibka(zagruzka, pr_kw={"ves": {"mnozhitel": m, "na_den": NA}})


@pytest.mark.parametrize("ves", [{"na_den": NA, "po_sile": {"maks": 2.0}}, {"na_den": NA, "storony": {"dlinnye": 0.5, "korotkie": 1.5}}, {"na_den": NA, "posle": POSLE}])
def test_na_den_vmeste_s_drugimi_vesami_oshibka(ves):
    oshibka(zagruzka, pr_kw={"ves": ves})


@pytest.mark.parametrize("kw", E53.DRUGIE + [{"cel2": CEL2}, {"dolya_oborota": E53.DOLYA}], ids=lambda k: ",".join(k))
def test_na_den_pri_drugih_polyah_bloka_oshibka(kw):
    oshibka(s_na_den, **kw)


@pytest.mark.parametrize("b1", [{"maks": 3.0}, {"otn_10": True}, {"stop": 0.5}], ids=lambda k: ",".join(k))
@pytest.mark.parametrize("pole", ["na_den", "cel2", "posle"])
def test_pole_pri_maks_otn_10_stop_oshibka(pole, b1):
    kw = {"na_den": dict(pr_kw={"ves": {"na_den": NA}}), "cel2": dict(cel2=CEL2), "posle": dict(pr_kw={"ves": {"mnozhitel": 1.0, "posle": POSLE}})}[pole]
    zagruzka(b1=b1)                                                                                     # контроль: у S1 само по себе загружается
    if pole == "posle" and "stop" in b1:
        return                                                                                          # K63: `stop` с `ves.posle` разрешён, см. test_posle_so_stop_...
    oshibka(zagruzka, b1=b1, **kw)


def test_posle_so_stop_zagruzhaetsya_i_hesh_otlichaetsya():
    """K63: `stop` с `ves.posle` больше не ошибка; хэш отличается от варианта без `stop`."""
    def hesh(**kw):
        b = {**K.ro("z", 5, 1.5, 0.5), "maks_signalov": 5, **kw}
        pr = dict(ves={"mnozhitel": 1.0, "posle": POSLE})
        return variant.hesh(K.variant_(K.pravila_d("razryv_otkr", b, "obe", **pr), K.pravila_d("razryv_otkr", {**b, "sila": "polosa_doh"}, "obe", **pr)))
    assert s_posle(b1={"stop": 0.5}, stop=0.5).ves.posle is not None
    assert hesh(stop=0.5) != hesh()


def test_na_den_tolko_pri_bloke_razryv_otkr():
    oshibka(K.variant_, K.pravila_d("nochnoj", K.nj(), ves={"na_den": NA}))


def test_na_den_dopustimye_sochetaniya():
    s_na_den(maks_signalov=None)
    s_na_den(zapret_korotkih=True, porog_storon=PS, zapas_do_celi=0.3, b1={"ili": ILI}, maks_signalov=5)
    s_na_den(porog_storon=PS, ili={**ILI, "porog_storon": PS}, b2={"ili": None})
    s_na_den(cel=None)                                                                                  # цель блока для na_den не нужна


# ---- razryv_otkr.cel2 -----------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_cel2_gruzitsya_x_bolshe_odnogo_dopustim():
    assert zagruzka(cel2=CEL2).razryv_otkr.cel2.dolya == 0.5 and zagruzka(cel2={"dolya": 0.33, "cel": 1.25}).razryv_otkr.cel2.cel == 1.25
    zagruzka(cel2={"dolya": 0.999, "cel": 0.5000001})


@pytest.mark.parametrize("c2", [{"dolya": 0.5, "cel": 0.5}, {"dolya": 0.5, "cel": 0.25}, {"dolya": 0.5, "cel": 0}, {"dolya": 0.5, "cel": -1}, {"dolya": 0, "cel": 1}, {"dolya": 1, "cel": 1}, {"dolya": -0.1, "cel": 1},
                                {"dolya": 1.5, "cel": 1}, {"dolya": float("nan"), "cel": 1}, {"dolya": 0.5, "cel": float("nan")}, {"dolya": 0.5, "cel": float("inf")}, {"dolya": 0.5}, {"cel": 1}, {"dolya": 0.5, "cel": 1, "lishnee": 1},
                                {"dolya": "0.5", "cel": 1}, {"dolya": True, "cel": 1}, {}])
def test_cel2_nedopustimye_znacheniya(c2):
    oshibka(zagruzka, cel2=c2)


def test_cel2_x_ne_bolshe_cel_oshibka_pri_drugom_cel():
    zagruzka(cel=0.25, cel2={"dolya": 0.5, "cel": 0.3})
    oshibka(zagruzka, cel=0.75, cel2={"dolya": 0.5, "cel": 0.75})
    oshibka(zagruzka, cel=0.75, cel2={"dolya": 0.5, "cel": 0.5})


def test_cel2_bez_celi_oshibka():
    oshibka(zagruzka, cel=None, cel2=CEL2)


@pytest.mark.parametrize("kw", E53.DRUGIE, ids=lambda k: ",".join(k))
def test_cel2_pri_drugih_polyah_bloka_oshibka(kw):
    zagruzka(**kw)                                                                                      # контроль: само по себе другое поле загружается
    oshibka(zagruzka, **kw, cel2=CEL2)


@pytest.mark.parametrize("pr_kw", [{"ves": {"po_sile": {"maks": 2.0}}}, {"ves": {"storony": {"dlinnye": 0.5, "korotkie": 1.5}}}, {"ves": {"na_den": NA}},
                                   {"ves": {"mnozhitel": 1.0, "posle": POSLE}}])
def test_cel2_pri_ves_po_sile_storony_na_den_posle_oshibka(pr_kw):
    zagruzka(pr_kw=pr_kw)
    oshibka(zagruzka, pr_kw=pr_kw, cel2=CEL2)


def test_cel2_dopustimye_sochetaniya():
    zagruzka(cel2=CEL2, zapret_korotkih=True, porog_storon=PS, zapas_do_celi=0.3, b1={"ili": ILI}, vyhod_vremya="15:00")
    zagruzka(cel2=CEL2, pr_kw={"ves": {"mnozhitel": 2.5}}, maks_signalov=5)
    zagruzka(cel2=CEL2, maks_signalov=None)


# ---- ves.posle ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_posle_gruzitsya_i_granica_17():
    p = s_posle()
    assert p.ves.posle.ishod == "ubytok" and p.ves.posle.dnej == 1 and p.ves.posle.koef == 0.5 and p.ves.mnozhitel == 1.0
    s_posle(mnozhitel=2.0, po={**POSLE, "koef": 1.7})                                                    # 2 · 1,7 · 5 = 17
    s_posle(mnozhitel=3.4, po={**POSLE, "ishod": "pribyl", "dnej": 250})                                 # 3,4 · 5 = 17; q ≤ 1 — множитель max(1, q) = 1
    oshibka(s_posle, mnozhitel=2.0, po={**POSLE, "koef": 1.71})
    oshibka(s_posle, mnozhitel=3.5)


@pytest.mark.parametrize("po", [{"ishod": "ubytok", "dnej": 0, "koef": 0.5}, {"ishod": "ubytok", "dnej": 251, "koef": 0.5}, {"ishod": "ubytok", "dnej": -1, "koef": 0.5}, {"ishod": "ubytok", "dnej": 1.5, "koef": 0.5},
                                {"ishod": "ubytok", "dnej": True, "koef": 0.5}, {"ishod": "ubytok", "dnej": 1, "koef": 0}, {"ishod": "ubytok", "dnej": 1, "koef": -0.5},
                                {"ishod": "ubytok", "dnej": 1, "koef": float("nan")}, {"ishod": "ubytok", "dnej": 1, "koef": float("inf")}, {"ishod": "ubytok", "dnej": 1, "koef": "0.5"},
                                {"ishod": "pribil", "dnej": 1, "koef": 0.5}, {"ishod": "", "dnej": 1, "koef": 0.5}, {"ishod": None, "dnej": 1, "koef": 0.5}, {"dnej": 1, "koef": 0.5}, {"ishod": "ubytok", "koef": 0.5},
                                {"ishod": "ubytok", "dnej": 1}, {"ishod": "ubytok", "dnej": 1, "koef": 0.5, "lishnee": 1}, {}])
def test_posle_nedopustimye_znacheniya(po):
    oshibka(s_posle, po)


def test_posle_trebuet_maks_signalov_i_mnozhitel_ne_menshe_1():
    oshibka(s_posle, maks_signalov=None)
    oshibka(zagruzka, pr_kw={"ves": {"mnozhitel": 0.5, "posle": POSLE}})
    assert zagruzka(pr_kw={"ves": {"posle": POSLE}}).ves.mnozhitel == 1.0                                # ключ можно опустить


@pytest.mark.parametrize("ves", [{"posle": POSLE, "po_sile": {"maks": 2.0}}, {"posle": POSLE, "storony": {"dlinnye": 0.5, "korotkie": 1.5}}])
def test_posle_vmeste_s_po_sile_ili_storony_oshibka(ves):
    oshibka(zagruzka, pr_kw={"ves": ves})


@pytest.mark.parametrize("kw", [k for k in E53.DRUGIE if "stop" not in k] + [{"cel2": CEL2}, {"dolya_oborota": E53.DOLYA}], ids=lambda k: ",".join(k))
def test_posle_pri_drugih_polyah_bloka_oshibka(kw):
    oshibka(s_posle, **kw)


def test_posle_dopustimye_sochetaniya():
    s_posle(mnozhitel=2.5, zapret_korotkih=True, porog_storon=PS, zapas_do_celi=0.3, b1={"ili": ILI}, maks_signalov=5)
    s_posle(po={"ishod": "pribyl", "dnej": 3, "koef": 0.25}, porog_storon=PS)
