"""K44: хэши прежних вариантов не меняются (хэш каждого варианта кругов 1–28 равен записанному в `KRUG_<N>.csv`); новые поля `razryv_otkr.obem_otkr`, `vchera`, `vchera_sigma` в хэш входят при значении
и не входят при `null` / отсутствии ключа; описание полей полное; ошибки загрузки и совместимость (`podtverzhdenie`, `stop`, `otn_10` — ошибка; `ves`, `sila = z` и `polosa_doh`, друг с другом — можно)."""
import dataclasses
import json
from pathlib import Path

import pandas as pd
import pytest

import kontr_pr_k28 as K
import kontr_pr_k42 as T42
import kontr_pr_k44 as T
from moex_volatility.kontr.pravila import krug, variant

DOC = Path(krug.VARIANTY).parent
OB = {"okno": 20, "maks": 1.5}


def test_hesh_variantov_kartochek_1_28_raven_zapisannomu_v_tablicah():
    vsego = 0
    for n in range(1, 29):
        kart = json.loads((Path(krug.VARIANTY) / f"KARTOCHKA_{n}.json").read_text(encoding="utf-8"))
        zapisano = pd.read_csv(DOC / f"KRUG_{n}.csv").groupby("variant")["hesh_varianta"].agg(lambda s: set(s))
        for i in kart["varianty"]:
            if "sborka" in json.loads((Path(krug.VARIANTY) / f"{i}.json").read_text(encoding="utf-8")):
                continue
            v = variant.zagruzit(Path(krug.VARIANTY) / f"{i}.json")
            if "opredelenie" in kart:
                v = dataclasses.replace(v, dividendy=True)
            assert zapisano[i] == {variant.hesh(v)[:16]}, (n, i)
            vsego += 1
    assert vsego >= 440


def var(**kw):
    a = K.pravila_d("razryv_otkr", K.ro("z", 20, 1.5, 0.5))
    b = K.pravila_d("razryv_otkr", {**K.ro("polosa_doh", 20, 2.0, 0.5), **kw})
    return variant.iz_slovarya({"id": "t", "S1": a, "S2": b, "den": "osnovnaya"})


def hesh_v(**kw):
    return variant.hesh(var(**kw))


@pytest.mark.parametrize("kw", [{"obem_otkr": OB}, {"vchera": "po"}, {"vchera": "protiv"}, {"vchera_sigma": {"maks": 1.0}}, {"vchera_sigma": {"min": 1.0}}])
def test_novoe_pole_null_ne_menyaet_hesh_znachenie_menyaet(kw):
    bez = hesh_v()
    nul = {k: None for k in kw}
    assert hesh_v(**nul) == bez
    assert hesh_v(**kw) != bez
    assert "obem_otkr" not in json.dumps(variant._bez_novyh_umolchanij(variant.v_slovar(var()))) and "vchera" not in json.dumps(variant.v_slovar(var()))


def test_raznye_znacheniya_dayut_raznye_heshi():
    heshi = {hesh_v(obem_otkr={"okno": 20, "maks": 1.5}), hesh_v(obem_otkr={"okno": 20, "maks": 2.5}), hesh_v(obem_otkr={"okno": 20, "min": 1.5}), hesh_v(obem_otkr={"okno": 10, "maks": 1.5}),
             hesh_v(vchera="po"), hesh_v(vchera="protiv"), hesh_v(vchera_sigma={"maks": 1.0}), hesh_v(vchera_sigma={"min": 1.0}), hesh_v(vchera="po", vchera_sigma={"min": 1.0})}
    assert len(heshi) == 9


def test_opisanie_poley_polnoe():
    polya = dict(variant.opisanie_poley())
    nuzhnye = {"razryv_otkr.obem_otkr.okno", "razryv_otkr.obem_otkr.maks", "razryv_otkr.obem_otkr.min", "razryv_otkr.vchera", "razryv_otkr.vchera_sigma.maks", "razryv_otkr.vchera_sigma.min"}
    assert nuzhnye <= set(polya) and all(polya.values())


@pytest.mark.parametrize("kw", [
    {"obem_otkr": {"okno": 4, "maks": 1.5}}, {"obem_otkr": {"okno": 251, "maks": 1.5}}, {"obem_otkr": {"okno": 20}}, {"obem_otkr": {"okno": 20, "maks": 1.5, "min": 1.0}},
    {"obem_otkr": {"okno": 20, "maks": 0.0}}, {"obem_otkr": {"okno": 20, "min": -1.0}}, {"obem_otkr": {"okno": 20, "maks": float("nan")}}, {"obem_otkr": {"okno": 20, "maks": float("inf")}},
    {"vchera": "net"}, {"vchera": "PO"}, {"vchera_sigma": {}}, {"vchera_sigma": {"maks": 1.0, "min": 1.0}}, {"vchera_sigma": {"maks": 0.0}}, {"vchera_sigma": {"min": -0.5}},
])
def test_oshibki_zagruzki(kw):
    with pytest.raises(variant.VariantOshibka):
        var(**kw)


@pytest.mark.parametrize("pole", [{"obem_otkr": OB}, {"vchera": "po"}, {"vchera_sigma": {"maks": 1.0}}])
@pytest.mark.parametrize("net", [{"podtverzhdenie": True}, {"stop": 1.5}, {"otn_10": True}])
def test_nesovmestimo_s_podtverzhdeniem_stop_otn_10(pole, net):
    with pytest.raises(variant.VariantOshibka):
        var(**pole, **net)
    var(**pole)                                                                        # контроль: без них — можно


def test_sovmestimo_drug_s_drugom_s_ves_i_obeimi_silami():
    v = var(obem_otkr=OB, vchera="po", vchera_sigma={"min": 1.0}, maks_signalov=5)
    assert v.S2.razryv_otkr.sila == "polosa_doh" and v.S2.razryv_otkr.vchera == "po"
    d = {"id": "t", "den": "osnovnaya", "S1": K.pravila_d("razryv_otkr", T.blok(obem=OB, vchera="protiv", sigma={"maks": 1.0}, maks_signalov=5), ves={"mnozhitel": 2.0}),
         "S2": K.pravila_d("razryv_otkr", T42.blok(obem_otkr=OB, vchera="po", vchera_sigma={"min": 1.0}, maks_signalov=5), ves={"mnozhitel": 1.6})}
    v = variant.iz_slovarya(d)
    assert v.S1.razryv_otkr.sila == "z" and v.S1.ves.mnozhitel == 2.0 and v.S2.ves.mnozhitel == 1.6


def test_json_zapis_chitaetsya_i_obratno():
    """Точная запись полей в JSON карточки."""
    d = {"id": "t", "den": "osnovnaya", "S1": K.pravila_d("razryv_otkr", {**K.ro("z", 20, 2.0, 0.5), "obem_otkr": {"okno": 20, "maks": 1.5}, "vchera": "po", "vchera_sigma": {"min": 1.0}}),
         "S2": K.pravila_d("razryv_otkr", {**K.ro("z", 20, 2.0, 0.5), "obem_otkr": {"okno": 20, "maks": None, "min": 1.5}})}
    v = variant.iz_slovarya(json.loads(json.dumps(d)))
    assert v.S1.razryv_otkr.obem_otkr.maks == 1.5 and v.S1.razryv_otkr.vchera_sigma.min == 1.0 and v.S2.razryv_otkr.obem_otkr.min == 1.5
