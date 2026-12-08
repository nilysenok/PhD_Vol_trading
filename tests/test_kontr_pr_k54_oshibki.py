"""K54: ошибки загрузки `razryv_otkr.porog_likvid`, `polosa_chas`, `polosa_den` (значения, обязательные ключи, стратегия, лишние ключи блока, несовместимость, `ves.mnozhitel · maks_signalov ≤ 17`) и допустимые сочетания."""
import pytest

import kontr_pr_k49 as T49
import kontr_pr_k54 as T
from moex_volatility.kontr.pravila import variant

ILI = {"sila": "polosa_doh", "okno": 5, "porog": 2.0}
LIKV = {"okno": 60, "luchshie": 8, "dlinnye": 1.5, "korotkie": 1.5}
PS = {"dlinnye": 2.0, "korotkie": 2.0}


def chas(**kw):
    b = {**T.blok_chas(maks=2, zapret=True), **kw}
    return T.variant_("polosa_chas", b, {**b, "sila": "polosa"}, **{})


def den(**kw):
    b = {**T.blok_den(cel=0.5, maks=2, zapret=True), **kw}
    return T.variant_("polosa_den", b, {**b, "sila": "polosa"})


def likv(**kw):
    """S1 — `z` с `porog_storon`, `porog_likvid` и `maks_signalov` (K.ro + поля); kw — замены полей блока."""
    from kontr_pr_k28 import pravila_d, variant_, ro
    b = {**ro("z", 5, 1.5, 0.5), "maks_signalov": 5, "porog_storon": PS, "porog_likvid": LIKV, **kw}
    return variant_(pravila_d("razryv_otkr", b, "obe"), pravila_d("razryv_otkr", {**b, "sila": "polosa_doh"}, "obe"))


def test_dopustimoe_gruzitsya():
    assert chas().S1.polosa_chas.okno == 5 and chas(okno=40).S1.polosa_chas.okno == 40 and chas().S2.polosa_chas.sila == "polosa"
    assert den().S1.polosa_den.cel == 0.5 and den().S2.polosa_den.cel is None
    assert likv().S1.razryv_otkr.porog_likvid.luchshie == 8


@pytest.mark.parametrize("fn,kw", [
    (chas, {"okno": 4}), (chas, {"okno": 2001}), (chas, {"cel": 0.0}), (chas, {"cel": 1.01}), (chas, {"cel": None}), (chas, {"cel": float("nan")}), (chas, {"s": "09:50"}), (chas, {"s": "10:10"}),
    (chas, {"po": "09:00"}), (chas, {"po": "19:00"}), (chas, {"s": "17:00", "po": "16:00"}), (chas, {"s": "10:5"}), (chas, {"maks_signalov": 0}), (chas, {"maks_signalov": 1.5}),
    (chas, {"zapret_korotkih": False}), (chas, {"porog_storon": {"dlinnye": 2.0}}), (chas, {"porog_storon": {"dlinnye": 0.0, "korotkie": 2.0}}), (chas, {"porog_storon": {"dlinnye": 2.0, "korotkie": -1.0}}),
    (chas, {"porog_storon": {"dlinnye": 2.0, "korotkie": 2.0, "lishnee": 1}}), (chas, {"porog_storon": None}), (chas, {"stop": 0.5}), (chas, {"ili": ILI}),
    (chas, {"maks": 3.0}), (chas, {"porog": 2.0}), (chas, {"vyhod_vremya": "15:00"}), (chas, {"limit": {"dolya": 0.25, "srok": 3}}),
    (den, {"okno": 4}), (den, {"okno": 251}), (den, {"dnej": 0}), (den, {"dnej": 61}), (den, {"dnej": 2.5}), (den, {"cel": 0.0}), (den, {"cel": 1.5}), (den, {"maks_signalov": 0}), (den, {"zapret_korotkih": False}),
    (den, {"porog_storon": {"korotkie": 2.0}}), (den, {"porog_storon": {"dlinnye": float("nan"), "korotkie": 2.0}}), (den, {"uderzhanie_dnej": 1}), (den, {"cel_storon": PS}),
])
def test_znacheniya_i_lishnie_klyuchi_blokov(fn, kw):
    fn()                                                                                                    # контроль: без замены загружается
    with pytest.raises(variant.VariantOshibka):
        fn(**kw)


def test_sila_tolko_svoej_strategii():
    from kontr_pr_k28 import pravila_d, variant_
    for imya, mk in (("polosa_chas", T.blok_chas), ("polosa_den", lambda **k: T.blok_den(cel=0.5, **k))):
        with pytest.raises(variant.VariantOshibka):
            variant_(pravila_d(imya, mk(sila="polosa"), "obe"), pravila_d(imya, mk(sila="polosa"), "obe"))      # S1 — polosa
        with pytest.raises(variant.VariantOshibka):
            variant_(pravila_d(imya, mk(sila="z"), "obe"), pravila_d(imya, mk(sila="z"), "obe"))                # S2 — z


def test_cel_dnevnoj_S1_obyazatelna_S2_net():
    from kontr_pr_k28 import pravila_d, variant_
    with pytest.raises(variant.VariantOshibka):
        variant_(pravila_d("polosa_den", T.blok_den(sila="z"), "obe"), pravila_d("polosa_den", T.blok_den(), "obe"))
    with pytest.raises(variant.VariantOshibka):
        variant_(pravila_d("polosa_den", T.blok_den(sila="z", cel=0.5), "obe"), pravila_d("polosa_den", T.blok_den(cel=0.5), "obe"))


@pytest.mark.parametrize("imya,bl", [("polosa_chas", T.blok_chas), ("polosa_den", T.blok_den)])
def test_ves_mnozhitel_na_maks_signalov(imya, bl):
    from kontr_pr_k28 import pravila_d, variant_
    def v(m, maks, ves=None):
        b = bl(maks=maks, **({"cel": 0.5} if imya == "polosa_den" else {}))
        b2 = {**b, "sila": "polosa", **({"cel": None} if imya == "polosa_den" else {})}
        kw = {"ves": {"mnozhitel": m}} if m else {}
        return variant_(pravila_d(imya, {**b, "sila": "z"}, "obe", **kw), pravila_d(imya, b2, "obe", **kw))
    assert v(8.5, 2).S1.ves.mnozhitel == 8.5 and v(2.0, 2).S1.ves.mnozhitel == 2.0                            # 8,5 · 2 = 17 — предел включён
    for m, maks in ((8.6, 2), (3.0, 6), (2.0, None), (1.0, 2), (0.5, 2), (float("nan"), 2)):
        with pytest.raises(variant.VariantOshibka):
            v(m, maks)


def test_ves_po_sile_i_storony_s_blokami_oshibka():
    from kontr_pr_k28 import pravila_d, variant_
    b = T.blok_chas(maks=2)
    for ves in ({"po_sile": {"maks": 2.0}}, {"storony": {"dlinnye": 1.0, "korotkie": 1.0}}, {"mnozhitel": 2.0, "storony": {"dlinnye": 1.0, "korotkie": 1.0}}):
        with pytest.raises(variant.VariantOshibka):
            variant_(pravila_d("polosa_chas", {**b, "sila": "z"}, "obe", ves=ves), pravila_d("polosa_chas", {**b, "sila": "polosa"}, "obe", ves=ves))


@pytest.mark.parametrize("pole", [{"maks_pozicij": 3}, {"otbor": {"oborot": {"okno": 20, "storona": "verh", "n": 5}}}, {"vhod_limit": {"dolya": 0.2, "srok": 3}}, {"vhod": {"razvorot": True}},
                                  {"tf_signala": "1h", "tf_vhoda": "1h"}, {"sessii": "vse"}, {"napravleniya": "korotkie"}, {"obem": {"min_obem": {"okno": 5, "doli": 1.0}}}, {"dop": {"serija": {"n": 3, "k": 2}}}])
@pytest.mark.parametrize("imya", ["polosa_chas", "polosa_den"])
def test_pole_nabora_pravil_pri_bloke_oshibka(imya, pole):
    from kontr_pr_k28 import pravila_d, variant_
    b = T.blok_chas() if imya == "polosa_chas" else T.blok_den(cel=0.5)
    s2 = {**b, "sila": "polosa", **({"cel": None} if imya == "polosa_den" else {})}
    nap, pole = pole.get("napravleniya", "obe"), {k: x for k, x in pole.items() if k != "napravleniya"}
    with pytest.raises(variant.VariantOshibka):
        variant_(pravila_d(imya, {**b, "sila": "z"}, nap, **pole), pravila_d(imya, s2, nap, **pole))


def test_blok_trebuet_den_osnovnaya_i_isklyuchaet_drugie_bloki():
    from kontr_pr_k28 import pravila_d, variant_, ro
    b = T.blok_chas()
    with pytest.raises(variant.VariantOshibka):
        variant_(pravila_d("polosa_chas", {**b, "sila": "z"}, "obe"), pravila_d("polosa_chas", {**b, "sila": "polosa"}, "obe"), den="fajl")
    for drugoj in ("razryv_otkr", "polosa_den"):
        extra = {drugoj: ro("z", 5, 1.5, 0.5) if drugoj == "razryv_otkr" else T.blok_den(sila="z", cel=0.5)}
        with pytest.raises(variant.VariantOshibka):
            variant_(pravila_d("polosa_chas", {**b, "sila": "z"}, "obe", **extra), pravila_d("polosa_chas", {**b, "sila": "polosa"}, "obe", **extra))


# ---- porog_likvid -----------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kw", [{"porog_storon": None}, {"porog_likvid": {**LIKV, "okno": 4}}, {"porog_likvid": {**LIKV, "okno": 251}}, {"porog_likvid": {**LIKV, "luchshie": 0}}, {"porog_likvid": {**LIKV, "luchshie": 17}},
                                {"porog_likvid": {**LIKV, "dlinnye": 0.0}}, {"porog_likvid": {**LIKV, "korotkie": -1.0}}, {"porog_likvid": {**LIKV, "dlinnye": float("nan")}}, {"porog_likvid": {**LIKV, "luchshie": 2.5}},
                                {"porog_likvid": {"okno": 60, "luchshie": 8, "dlinnye": 1.5}}, {"porog_likvid": {"luchshie": 8, "dlinnye": 1.5, "korotkie": 1.5}}, {"porog_likvid": {**LIKV, "lishnee": 1}},
                                {"ili": {**ILI, "porog_storon": PS}}, {"stop": 0.5}, {"vtoroj_den": "dobavit"}, {"cel_storon": PS}, {"oborot_rang": {"okno": 60, "luchshie": 8}}, {"cel_posle": {"vremya": "10:50", "cel": 0.25}},
                                {"mediana_maks": 1.0}, {"filtr_dlinnyh": {"vid": "trend", "okno": 20}}, {"povtor": 1}, {"maks_signalov_storony": 3, "maks_signalov": None}, {"sila": "diapazon", "porog": 0.0}])
def test_porog_likvid_oshibki(kw):
    likv()
    with pytest.raises(variant.VariantOshibka):
        likv(**kw)


def test_porog_likvid_sovmestimost():
    assert likv(ili=ILI).S1.razryv_otkr.ili is not None and likv(zapret_korotkih=True).S1.razryv_otkr.zapret_korotkih
    assert likv(dolya_oborota={"kapital_mln": 10, "dolya": 0.25}).S1.razryv_otkr.dolya_oborota is not None and likv(za_diapazon="obe").S1.razryv_otkr.za_diapazon == "obe"
    from kontr_pr_k28 import pravila_d, variant_, ro
    b = {**ro("z", 5, 1.5, 0.5), "maks_signalov": 5, "porog_storon": PS, "porog_likvid": LIKV}
    assert variant_(pravila_d("razryv_otkr", b, "obe", ves={"mnozhitel": 3.0}), pravila_d("razryv_otkr", {**b, "sila": "polosa_doh"}, "obe", ves={"mnozhitel": 3.0})).S1.ves.mnozhitel == 3.0
    assert T49 is not None
