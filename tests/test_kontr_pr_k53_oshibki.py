"""K53: ошибки загрузки `dolya_oborota`, `za_diapazon`, `sila` = `atr` | `z_mad` | `polosa_mad`, `ili.porog_storon` (значения, обязательные ключи, стратегия, несовместимость с прочими полями блока, `ves.po_sile`, `ves.storony`)
и допустимые сочетания (`porog_storon`, `zapret_korotkih`, `ili`, `ves.mnozhitel`, `maks_signalov`, `cel`, `vyhod_vremya`)."""
import pytest

import kontr_pr_k53 as H
from moex_volatility.kontr.pravila import variant

ILI = {"sila": "polosa_doh", "okno": 5, "porog": 2.0}
PS = {"dlinnye": 2.5, "korotkie": 2.0}
DOLYA = {"kapital_mln": 10, "dolya": 0.25}
DRUGIE = [{"uderzhanie_dnej": 1}, {"vtoroj_den": "dobavit"}, {"povtor": 1}, {"limit": {"dolya": 0.25, "srok": 3}}, {"podtverzhdenie": True}, {"stop": 0.5}, {"maks_signalov_storony": 3, "maks_signalov": None},
          {"cel_posle": {"vremya": "10:50", "cel": 0.25}}, {"oborot_rang": {"okno": 60, "luchshie": 8}}, {"mediana_maks": 1.0}, {"filtr_dlinnyh": {"vid": "trend", "okno": 20}}]
POLYA = {"dolya_oborota": DOLYA, "za_diapazon": "obe"}


def zagruzka(**kw):
    return H.pravila_s(okno=5, porog=1.5, **kw)


@pytest.mark.parametrize("pole", sorted(POLYA))
def test_dopustimoe_gruzitsya(pole):
    assert getattr(zagruzka(**{pole: POLYA[pole]}).razryv_otkr, pole) == (variant.ro.dob.DolyaOborota(10.0, 0.25) if pole == "dolya_oborota" else "obe")


@pytest.mark.parametrize("kw", DRUGIE, ids=lambda k: ",".join(k))
@pytest.mark.parametrize("pole", sorted(POLYA))
def test_pole_pri_drugih_polyah_bloka_oshibka(pole, kw):
    zagruzka(**kw)                                                                                      # контроль: само по себе другое поле загружается
    with pytest.raises(variant.VariantOshibka):
        zagruzka(**kw, **{pole: POLYA[pole]})


@pytest.mark.parametrize("kw", [{"kapital_mln": 0, "dolya": 0.25}, {"kapital_mln": -1, "dolya": 0.25}, {"kapital_mln": float("nan"), "dolya": 0.25}, {"kapital_mln": 10, "dolya": 0}, {"kapital_mln": 10, "dolya": 1.01},
                                {"kapital_mln": 10, "dolya": -0.1}, {"kapital_mln": 10, "dolya": float("nan")}, {"kapital_mln": 10}, {"dolya": 0.25}, {"kapital_mln": 10, "dolya": 0.25, "lishnee": 1},
                                {"kapital_mln": "10", "dolya": 0.25}, {"kapital_mln": True, "dolya": 0.25}])
def test_dolya_oborota_znacheniya(kw):
    with pytest.raises(variant.VariantOshibka):
        zagruzka(dolya_oborota=kw)


@pytest.mark.parametrize("pole", sorted(POLYA))
def test_pole_pri_maks_oshibka(pole):
    H.pravila_s(b1={"maks": 3.0}, okno=5, porog=1.5)                                                      # контроль: `maks` у S1 сам по себе загружается
    with pytest.raises(variant.VariantOshibka):
        H.pravila_s(b1={"maks": 3.0}, okno=5, porog=1.5, **{pole: POLYA[pole]})


def test_dolya_oborota_granicy_dopustimy():
    assert zagruzka(dolya_oborota={"kapital_mln": 0.001, "dolya": 1}).razryv_otkr.dolya_oborota.dolya == 1.0


@pytest.mark.parametrize("pr_kw", [{"ves": {"po_sile": {"maks": 2.0}}}, {"ves": {"storony": {"dlinnye": 0.5, "korotkie": 1.5}}}])
@pytest.mark.parametrize("pole", sorted(POLYA))
def test_pole_pri_ves_po_sile_ili_storony_oshibka(pole, pr_kw):
    zagruzka(pr_kw=pr_kw)                                                                               # контроль: вес сам по себе загружается
    with pytest.raises(variant.VariantOshibka):
        zagruzka(pr_kw=pr_kw, **{pole: POLYA[pole]})


@pytest.mark.parametrize("pole", sorted(POLYA))
def test_pole_pri_sile_ne_iz_dopustimyh_oshibka(pole):
    for b1, b2 in (({"sila": "diapazon", "porog": 0.0}, {}), ({"sila": "vchera_z"}, {}), ({}, {"sila": "polosa"}), ({}, {"sila": "polosa_10m"})):
        with pytest.raises(variant.VariantOshibka):
            H.pravila_s(b1=b1, b2=b2, okno=5, porog=1.5, **{pole: POLYA[pole]})


@pytest.mark.parametrize("pole", sorted(POLYA))
def test_dopustimye_sochetaniya(pole):
    for kw in ({"porog_storon": PS}, {"zapret_korotkih": True}, {"ili": ILI}, {"ili": {**ILI, "porog_storon": PS}, "porog_storon": PS}, {"vyhod_vremya": "15:00"}, {"maks_signalov": 1}, {"cel": 0.3}):
        zagruzka(**kw, **{pole: POLYA[pole]})
    zagruzka(pr_kw={"ves": {"mnozhitel": 2.5}}, **{pole: POLYA[pole]})
    assert getattr(zagruzka(**{pole: POLYA[pole]}), "razryv_otkr").sila == "z" and zagruzka(**{pole: POLYA[pole]}).razryv_otkr.okno == 5        # S1 — z, S2 (polosa_doh) — те же поля


@pytest.mark.parametrize("vid", ["", "OBE", "dlinnaya", "korotkie", "da", True, 1, 0.5])
def test_za_diapazon_znacheniya(vid):
    with pytest.raises(variant.VariantOshibka):
        zagruzka(za_diapazon=vid)


# ---- sila ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_sila_novaya_u_svoej_strategii():
    assert H.pravila_s(b1={"sila": "atr"}, okno=5, porog=1.5).razryv_otkr.sila == "atr"
    assert H.pravila_s(b1={"sila": "z_mad"}, okno=5, porog=1.5).razryv_otkr.sila == "z_mad"
    assert H.pravila_s("S2", b2={"sila": "polosa_mad"}, okno=5, porog=1.5).razryv_otkr.sila == "polosa_mad"
    for b1, b2 in (({}, {"sila": "atr"}), ({}, {"sila": "z_mad"}), ({"sila": "polosa_mad"}, {})):
        with pytest.raises(variant.VariantOshibka):
            H.pravila_s(b1=b1, b2=b2, okno=5, porog=1.5)


@pytest.mark.parametrize("sila", ["atr", "z_mad"])
@pytest.mark.parametrize("kw", DRUGIE, ids=lambda k: ",".join(k))
def test_sila_pri_drugih_polyah_bloka_oshibka(sila, kw):
    with pytest.raises(variant.VariantOshibka):
        H.pravila_s(b1={"sila": sila}, okno=5, porog=1.5, **kw)


def test_polosa_mad_pri_drugih_polyah_bloka_oshibka():
    for kw in DRUGIE[:3] + [{"stop": 0.5}]:
        with pytest.raises(variant.VariantOshibka):
            H.pravila_s("S2", b2={"sila": "polosa_mad"}, okno=5, porog=1.5, **kw)


@pytest.mark.parametrize("sila", ["atr", "z_mad"])
def test_sila_dopustimye_sochetaniya(sila):
    for kw in ({"porog_storon": PS}, {"zapret_korotkih": True}, {"ili": ILI}, {"ili": {**ILI, "porog_storon": PS}, "porog_storon": PS}, {"vyhod_vremya": "15:00"}, {"maks_signalov": 1}, {"cel": 0.3}):
        assert H.pravila_s(b1={"sila": sila}, okno=5, porog=1.5, **kw).razryv_otkr.sila == sila
    assert H.pravila_s(b1={"sila": sila}, okno=5, porog=1.5, pr_kw={"ves": {"mnozhitel": 2.5}}).ves.mnozhitel == 2.5


@pytest.mark.parametrize("sila", ["atr", "z_mad"])
@pytest.mark.parametrize("kw", [{"okno": 4}, {"okno": 251}, {"porog": 0}, {"porog": -1.0}, {"porog": float("nan")}])
def test_sila_okno_i_porog(sila, kw):
    with pytest.raises(variant.VariantOshibka):
        H.pravila_s(b1={"sila": sila}, **{"okno": 5, "porog": 1.5, **kw})


# ---- ili.porog_storon ----------------------------------------------------------------------------------------------------------------------------------------------------------------------
def p_ili(ips, **kw):
    return H.pravila_s(okno=5, porog=1.5, ili={**ILI, **({} if ips is None else {"porog_storon": ips})}, **kw)


def test_ili_porog_storon_gruzitsya_i_trebuet_porog_storon_bloka():
    assert p_ili(PS, porog_storon=PS).razryv_otkr.ili.porog_storon.korotkie == 2.0
    assert p_ili(None, porog_storon=PS).razryv_otkr.ili.porog_storon is None and p_ili(None).razryv_otkr.ili.porog_storon is None
    with pytest.raises(variant.VariantOshibka):
        p_ili(PS)


@pytest.mark.parametrize("ips", [{"dlinnye": 0, "korotkie": 2.0}, {"dlinnye": 2.0, "korotkie": -1.0}, {"dlinnye": float("nan"), "korotkie": 2.0}, {"dlinnye": 2.0}, {"korotkie": 2.0}, {"dlinnye": "2", "korotkie": 2.0},
                                 {"dlinnye": 2.0, "korotkie": 2.0, "lishnee": 1}])
def test_ili_porog_storon_znacheniya(ips):
    with pytest.raises(variant.VariantOshibka):
        p_ili(ips, porog_storon=PS)


def test_ili_sila_vtorogo_usloviya_tolko_z_ili_polosa_doh_osnovnoe_mozhet_byt_novym():
    for sila in ("atr", "z_mad"):
        with pytest.raises(variant.VariantOshibka):
            H.pravila_s(okno=5, porog=1.5, ili={**ILI, "sila": sila})
