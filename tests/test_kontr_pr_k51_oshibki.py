"""K51: ошибки загрузки `ves.storony`, `razryv_otkr.cel_posle`, `oborot_rang`, `mediana_maks` (значения, обязательные ключи, условие `mnozhitel · max(a, b) · maks_signalov ≤ 17`, `c < cel`,
несовместимость между собой и с `vtoroj_den`, `uderzhanie_dnej`, `povtor`, `limit`, `podtverzhdenie`, `stop`, `maks_signalov_storony`, `diapazon`, `ves.po_sile`; `cel_storon`, `otn_10` — у `cel_posle`)
и допустимые сочетания (`porog_storon`, `zapret_korotkih`, `ili`, `ves.mnozhitel`, `maks_signalov`)."""
import pytest

import kontr_pr_k51 as T
from moex_volatility.kontr.pravila import variant

ST = {"dlinnye": 0.5, "korotkie": 1.5}
POLYA = {"cel_posle": {"vremya": "10:50", "cel": 0.25}, "oborot_rang": {"okno": 60, "luchshie": 8}, "mediana_maks": 1.0}
DRUGIE = {"vtoroj_den": {"vtoroj_den": "dobavit"}, "uderzhanie_dnej": {"uderzhanie_dnej": 1}, "povtor": {"povtor": 1}, "limit": {"limit": {"dolya": 0.25, "srok": 3}},
          "podtverzhdenie": {"podtverzhdenie": True}, "stop": {"stop": 0.5}, "maks_signalov_storony": {"maks_signalov": None, "maks_signalov_storony": 3}}


def pr(pole, znachenie, **kw):
    """S1 с одним из трёх полей блока; `ves.storony` — отдельно (`pr_storony`)."""
    return T.pravila(**{pole: znachenie}, **kw)


def pr_storony(storony=ST, m=None, **kw):
    ves = {"storony": storony, **({} if m is None else {"mnozhitel": m})}
    return T.pravila(pr_kw={"ves": ves}, **{"maks_signalov": 5, **kw})


@pytest.mark.parametrize("pole", sorted(POLYA))
def test_dopustimoe_gruzitsya(pole):
    assert getattr(pr(pole, POLYA[pole]).razryv_otkr, pole) is not None
    assert pr_storony().ves.storony.korotkie == 1.5 and pr_storony(m=1.5).ves.mnozhitel == 1.5


@pytest.mark.parametrize("cp", [{"vremya": "10:50", "cel": 0.5}, {"vremya": "10:50", "cel": 0.6}, {"vremya": "10:50", "cel": 0.0}, {"vremya": "10:50", "cel": -0.1}, {"vremya": "10:50", "cel": float("nan")},
                                {"vremya": "10:55", "cel": 0.25}, {"vremya": "09:40", "cel": 0.25}, {"vremya": "19:00", "cel": 0.25}, {"vremya": "1050", "cel": 0.25}, {"vremya": "", "cel": 0.25},
                                {"vremya": "10:50"}, {"cel": 0.25}, {"vremya": "10:50", "cel": 0.25, "lishnee": 1}, {"vremya": 1050, "cel": 0.25}])
def test_cel_posle_znacheniya(cp):
    with pytest.raises(variant.VariantOshibka):
        pr("cel_posle", cp)


def test_cel_posle_granicy_dopustimy_i_trebuet_cel_bloka():
    assert pr("cel_posle", {"vremya": "09:50", "cel": 0.49}).razryv_otkr.cel_posle.vremya == "09:50"
    assert pr("cel_posle", {"vremya": "18:50", "cel": 1e-6}).razryv_otkr.cel_posle.cel == 1e-6
    with pytest.raises(variant.VariantOshibka, match="cel_posle"):
        pr("cel_posle", POLYA["cel_posle"], cel=None)
    with pytest.raises(variant.VariantOshibka, match="cel_posle"):
        pr("cel_posle", POLYA["cel_posle"], cel_storon={"dlinnye": 0.5, "korotkie": 0.75})
    with pytest.raises(variant.VariantOshibka, match="cel_posle|otn_10"):
        pr("cel_posle", POLYA["cel_posle"], otn_10=True)


@pytest.mark.parametrize("o", [{"okno": 60}, {"okno": 60, "luchshie": 8, "hudshie": 8}, {"okno": 60, "luchshie": 0}, {"okno": 60, "hudshie": 17}, {"okno": 60, "luchshie": 2.5},
                               {"okno": 4, "luchshie": 8}, {"okno": 251, "luchshie": 8}, {"luchshie": 8}, {"okno": 60, "luchshie": 8, "lishnee": 1}, {"okno": 60, "luchshie": True}, {"okno": 60.5, "luchshie": 8}])
def test_oborot_rang_znacheniya(o):
    with pytest.raises(variant.VariantOshibka):
        pr("oborot_rang", o)


def test_oborot_rang_granicy_dopustimy():
    for o in ({"okno": 5, "luchshie": 1}, {"okno": 250, "hudshie": 16}, {"okno": 20, "hudshie": 9}, {"okno": 120, "luchshie": 12}):
        assert pr("oborot_rang", o).razryv_otkr.oborot_rang.okno == o["okno"]


@pytest.mark.parametrize("k", [0, 0.0, -1.0, float("nan"), float("inf"), True, "1", [1.0]])
def test_mediana_maks_znachenie(k):
    with pytest.raises(variant.VariantOshibka):
        pr("mediana_maks", k)


@pytest.mark.parametrize("st", [{"dlinnye": 0.0, "korotkie": 1.5}, {"dlinnye": 0.5, "korotkie": -1.0}, {"dlinnye": float("nan"), "korotkie": 1.5}, {"dlinnye": 0.5}, {"korotkie": 1.5},
                                {"dlinnye": 0.5, "korotkie": 1.5, "lishnee": 1}, {"dlinnye": True, "korotkie": 1.5}, {"dlinnye": "1", "korotkie": 1.5}])
def test_ves_storony_znacheniya(st):
    with pytest.raises(variant.VariantOshibka):
        pr_storony(st)


def test_ves_storony_uslovie_17():
    assert pr_storony({"dlinnye": 0.5, "korotkie": 3.4}).ves.storony.korotkie == 3.4                                # 1 · 3,4 · 5 = 17: граница включена
    assert pr_storony({"dlinnye": 2.0, "korotkie": 1.0}, m=1.7).ves.mnozhitel == 1.7                                # 1,7 · 2 · 5 = 17
    for st, m in (({"dlinnye": 0.5, "korotkie": 3.5}, None), ({"dlinnye": 2.0, "korotkie": 1.0}, 1.75), ({"dlinnye": 4.0, "korotkie": 1.0}, None)):
        with pytest.raises(variant.VariantOshibka, match="ves.storony"):
            pr_storony(st, m)
    with pytest.raises(variant.VariantOshibka, match="mnozhitel"):
        pr_storony(m=0.5)                                                                                          # при storony mnozhitel ≥ 1 (число < 1 — ошибка)
    with pytest.raises(variant.VariantOshibka, match="maks_signalov"):
        pr_storony(maks_signalov=None)                                                                              # нужен maks_signalov


def test_ves_storony_tolko_pri_bloke_razryv_otkr():
    d = {"id": "x", "S1": {"maks_pozicij": 5, "ves": {"storony": ST}, "vyhod": {"srednyaya": {"tip": "z"}}}, "S2": {"vyhod": {"srednyaya": {"tip": "z"}}}}
    with pytest.raises(variant.VariantOshibka, match="razryv_otkr"):
        variant.iz_slovarya(d)


@pytest.mark.parametrize("a,b", [("cel_posle", "oborot_rang"), ("cel_posle", "mediana_maks"), ("oborot_rang", "mediana_maks"), ("cel_posle", "ves.storony"), ("oborot_rang", "ves.storony"), ("mediana_maks", "ves.storony")])
def test_chetyre_polya_mezhdu_soboj_ne_sovmestimy(a, b):
    kw = {k: POLYA[k] for k in (a, b) if k in POLYA}
    with pytest.raises(variant.VariantOshibka, match="вместе не определены"):
        T.pravila(pr_kw={"ves": {"storony": ST}} if "ves.storony" in (a, b) else None, **{"maks_signalov": 5, **kw})


@pytest.mark.parametrize("drugoe", sorted(DRUGIE))
def test_drugie_polya_dopustimy_sami(drugoe):
    assert T.pravila(**DRUGIE[drugoe]).razryv_otkr is not None


@pytest.mark.parametrize("drugoe", sorted(DRUGIE))
@pytest.mark.parametrize("pole", sorted(POLYA) + ["ves.storony"])
def test_oshibka_s_polyami_drugih_krugov(pole, drugoe):
    with pytest.raises(variant.VariantOshibka):
        if pole == "ves.storony":
            T.pravila(pr_kw={"ves": {"storony": ST}}, **{"maks_signalov": 5, **DRUGIE[drugoe]})
        else:
            pr(pole, POLYA[pole], **DRUGIE[drugoe])


@pytest.mark.parametrize("pole", sorted(POLYA) + ["ves.storony"])
def test_oshibka_s_diapazonom_i_po_sile(pole):
    kw = {"maks_signalov": 5}
    for kk in ({"s1": {"sila": "diapazon", "okno": 20, "porog": 0.0}}, {"pr_kw": {"ves": {"po_sile": {"maks": 1.5}, **({"storony": ST} if pole == "ves.storony" else {})}}}):
        with pytest.raises(variant.VariantOshibka, match=pole.replace("ves.storony", "ves")):
            T.pravila(**kw, **kk, **({} if pole == "ves.storony" else {pole: POLYA[pole]}), **({"pr_kw": {"ves": {"storony": ST}}} if pole == "ves.storony" and "pr_kw" not in kk else {}))


@pytest.mark.parametrize("pole", sorted(POLYA) + ["ves.storony"])
def test_sovmestimost_s_polyami_kruga(pole):
    ili = {"sila": "polosa_doh", "okno": 5, "porog": 1.0}
    kw = dict(porog_storon={"dlinnye": 2.5, "korotkie": 2.0}, zapret_korotkih=True, ili=ili, maks_signalov=5)
    if pole == "ves.storony":
        p = T.pravila(pr_kw={"ves": {"mnozhitel": 1.5, "storony": ST}}, **kw)
        assert p.ves.mnozhitel == 1.5 and p.ves.storony is not None
    else:
        p = T.pravila(pr_kw={"ves": {"mnozhitel": 2.0}}, **kw, **{pole: POLYA[pole]})
        assert p.ves.mnozhitel == 2.0 and getattr(p.razryv_otkr, pole) is not None
