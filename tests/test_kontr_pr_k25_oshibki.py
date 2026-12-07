"""K25, G7: ошибки загрузки при `rang` ≠ null — по списку контракта (`KARTOCHKA_14.md`); допустимое грузится; `rang` входит в хэш, `rang = null` — нет: хэши всех карточек
без `rang` равны хэшу по правилам до K25 (эталон — копия прежней логики в тесте)."""
import copy
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pytest

import kontr_pr_k25 as K
from moex_volatility.kontr.pravila import krug, variant

VYH = {"srednyaya": {"tip": "net"}}


def karta(sid="S1", **kw):
    d = K.pravila_d(sid)
    d.update(kw)
    return variant.iz_slovarya({"id": "n", "S1": d if sid == "S1" else K.pravila_d("S1"), "S2": d if sid == "S2" else K.pravila_d("S2"), "den": "osnovnaya",
                                "dividendy": True})


def test_dopustimoe_gruzitsya():
    for kw in ({}, {"vyhod": {**VYH, "max_bar": 3}}, {"rynok": {"rezhim": "vyshe", "tf": "1d", "okno": 200}},
               {"trend": {"rezhim": "po_trendu", "tf": "1d", "okno": 200}}, {"dop": {"rezhim_vol_max": 1.5}, "obem": {"min_obem": {"okno": 4, "doli": 0.5}}},
               {"rang": K.rang_d("S1", okno=8, n=16, sila_okno=250, porog=1.5)}, {"rang": K.rang_d("S1", okno=1, n=1, sila_okno=5)}):
        assert karta(**kw).S1.rang is not None
    assert karta("S2").S2.rang.sila == "polosa"


@pytest.mark.parametrize("kw", [
    {"tf_signala": "1w"}, {"tf_vhoda": "1h", "tf_signala": "1h"}, {"tf_signala": "4h", "tf_vhoda": "1h"},      # tf_signala или tf_vhoda не 1d
    {"napravleniya": "obe"},
    {"vhod": {"okno": 20, "porog": 2.0, "baza": "otnositelno_indeksa"}}, {"vhod": {"okno": 20, "porog": 2.0, "razvorot": True}},
    {"vyhod": {"srednyaya": {"tip": "z", "z": 0.5}}}, {"vyhod": {"srednyaya": {"tip": "net"}, "stop_atr": 2.0}},
    {"vyhod": {"srednyaya": {"tip": "net"}, "cel_atr": 2.0}},
    {"vyhod": {"srednyaya": {"tip": "net"}, "stop_atr": 2.0, "cel_atr": 3.0, "chastichnyj": {"doliya": 0.5, "uroven_atr": 1.0}}},
    {"vyhod": {"srednyaya": {"tip": "net"}, "pauza": 2}},
    {"otbor": {"n_sil": 3}}, {"otbor": {"pribylnost": {"okno_let": 2, "min_summa": 0.0}}}, {"otbor": {"sila": "vyhod"}},
    {"ansambl": {"vhod.okno": [10, 20]}}, {"parametry": {"rezhim": "svoi", "setka": {"vhod.okno": [10, 20]}}},
])
def test_vne_kontrakta_oshibka_zagruzki(kw):
    with pytest.raises(variant.VariantOshibka):
        karta(**kw)


@pytest.mark.parametrize("rang", [
    {**K.rang_d("S1"), "period": "den"}, {**K.rang_d("S1"), "okno": 0}, {**K.rang_d("S1"), "okno": 9}, {**K.rang_d("S1"), "n": 0}, {**K.rang_d("S1"), "n": 17},
    {**K.rang_d("S1"), "sila": "vyhod"}, {**K.rang_d("S1"), "sila": "polosa"},                                  # у S1 только z
    {**K.rang_d("S1"), "sila_okno": 4}, {**K.rang_d("S1"), "sila_okno": 251}, {**K.rang_d("S1"), "porog": 0}, {**K.rang_d("S1"), "porog": -1.0},
    {**K.rang_d("S1"), "okno": 1.5}, {**K.rang_d("S1"), "n": True}, {**K.rang_d("S1"), "lishnee": 1},
    {"period": "nedelya", "okno": 1, "n": 3, "sila": "z"},                                                      # нет sila_okno
])
def test_znacheniya_rang_vne_dopuska(rang):
    with pytest.raises(variant.VariantOshibka):
        karta(rang=rang)


def test_sila_z_u_S2_oshibka():
    with pytest.raises(variant.VariantOshibka):
        karta("S2", rang=K.rang_d("S1"))


def test_bez_rang_nuzhen_vyhod_kak_prezhde():
    d = K.pravila_d("S1")
    del d["rang"]
    with pytest.raises(variant.VariantOshibka):
        variant.iz_slovarya({"id": "n", "S1": d, "S2": d})            # tip net без max_bar, стопов и rang — «нет ни одного выхода»


KLYUCHI_DO_K25 = frozenset({"tf_signala", "tf_vhoda", "sessii", "napravleniya", "vhod", "trend", "obem", "rynok",
                            "dop", "vyhod", "otbor", "parametry", "ansambl"})      # поля Pravila на коммите 691ffa985 (до K25)


KLYUCHI_BLOKOV_DO_K25 = {     # ключи вложенных блоков, входившие в хэш и при null на коммите 691ffa985; остальные (K16+) — только при не-null
    "vhod": frozenset({"okno", "porog", "razvorot", "baza", "beta_okno", "gruppy"}),
    "trend": frozenset({"rezhim", "tf", "okno", "naklon", "adx_okno", "adx_porog"}),
    "obem": frozenset({"min_obem", "max_obem", "oborot"}),
    "rynok": frozenset({"rezhim", "tf", "okno"}),
    "dop": frozenset({"rezhim_vol_max", "serija"}),
    "vyhod": frozenset({"srednyaya", "max_bar", "stop_atr", "cel_atr", "atr_okno", "pauza", "chastichnyj"}),
    "otbor": frozenset({"n_sil", "sila", "pribylnost"}),
    "parametry": frozenset({"rezhim", "setka", "kriterij", "okno_let"}),
}


PODBLOKI_DO_K25 = {      # ключи вложенных в блоки словарей на коммите 691ffa985
    "vyhod.srednyaya": frozenset({"tip", "z", "doliya"}), "vyhod.chastichnyj": frozenset({"doliya", "uroven_atr"}),
    "otbor.pribylnost": frozenset({"okno_let", "min_summa"}), "obem.min_obem": frozenset({"okno", "doli"}),
    "obem.max_obem": frozenset({"okno", "doli"}), "obem.oborot": frozenset({"okno", "min_rub"}),
    "dop.serija": frozenset({"n", "k"}), "dop.cena_z": frozenset({"okno", "porog"}),
}


def ubrat_novye_null(d_sid):
    """Из любого блока (и вложенного словаря) убирает ключи вне состава до K25 со значением null; не-null остаётся."""
    izvestnye = {**KLYUCHI_BLOKOV_DO_K25, **PODBLOKI_DO_K25}

    def obhod(x, put):
        if not isinstance(x, dict):
            return
        izv = izvestnye.get(put)
        if izv is not None:
            for k in [k for k in x if k not in izv and x[k] is None]:
                del x[k]
        for k, val in x.items():
            obhod(val, f"{put}.{k}")

    for blok in KLYUCHI_BLOKOV_DO_K25:
        obhod(d_sid[blok], blok)



def novye_bloki(d_sid):
    """Ключи правил стратегии, которых не было до K25 (rang, razryv_div, ...)."""
    return [k for k in d_sid if k not in KLYUCHI_DO_K25]


def est_novyj_blok(d_sid):
    """Задан ли хотя бы один блок, появившийся с K25 и позже: для такой карточки эталона «до K25» нет."""
    return any(d_sid[k] is not None for k in novye_bloki(d_sid))


def hesh_do_k25(v):
    """Хэш по правилам до K25: описание без блоков, появившихся с K25 (все null), прежняя очистка умолчаний K16–K21."""
    d = json.loads(json.dumps(asdict(v)))
    for sid in ("S1", "S2"):
        assert not est_novyj_blok(d[sid]), "эталон «до K25» не определён для карточки с заданным новым блоком"
        for k in novye_bloki(d[sid]):
            del d[sid][k]
        if d[sid]["vhod"].get("baza") == "cena":
            del d[sid]["vhod"]["baza"]
        ubrat_novye_null(d[sid])        # ключ, которого не было до K25: null (умолчание) не входит в хэш, не-null входит
        if d[sid]["vhod"].get("beta_okno") == variant.proverka_k21.BETA_OKNO:
            del d[sid]["vhod"]["beta_okno"]
        if not d[sid]["vhod"].get("gruppy"):
            d[sid]["vhod"].pop("gruppy", None)
        if d[sid].get("ansambl") is None:
            d[sid].pop("ansambl", None)
    if d.get("dividendy") is False:
        del d["dividendy"]
    if d.get("den") == "fajl":
        del d["den"]
    return hashlib.sha256(json.dumps(d, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def test_hesh_kartochek_bez_rang_raven_prezhnemu():
    fajly = sorted(Path(krug.VARIANTY).glob("*.json"))
    proverino = 0
    for f in fajly:
        d = json.loads(f.read_text(encoding="utf-8"))
        if "S1" not in d:
            continue
        v = variant.zagruzit(f)
        a = json.loads(json.dumps(asdict(v)))
        if est_novyj_blok(a["S1"]) or est_novyj_blok(a["S2"]):          # эталон «до K25» только для карточек без новых блоков
            continue
        assert variant.hesh(v) == hesh_do_k25(v), f.name
        proverino += 1
    assert proverino >= 280


def test_hesh_vklyuchaet_rang_a_null_ne_vhodit():
    a, b = karta(), karta(rang=K.rang_d("S1", n=3))
    assert variant.hesh(a) != variant.hesh(b)
    assert variant.hesh(karta(rang=K.rang_d("S1", sila_okno=60))) != variant.hesh(karta(rang=K.rang_d("S1", sila_okno=40)))
    assert variant.hesh(karta(rang=K.rang_d("S1", porog=1.0))) != variant.hesh(karta(rang=K.rang_d("S1")))
    d = K.pravila_d("S1")
    d["rang"] = None
    d.update({"vyhod": {"srednyaya": {"tip": "z", "z": 0.5}}})
    sbez = {k: v for k, v in d.items() if k != "rang"}
    assert variant.hesh(variant.iz_slovarya({"id": "n", "S1": d, "S2": d})) == variant.hesh(variant.iz_slovarya({"id": "n", "S1": sbez, "S2": sbez}))
    assert "rang" not in json.dumps(variant.v_slovar(variant.iz_slovarya({"id": "n", "S1": d, "S2": d})) and variant._bez_novyh_umolchanij(
        variant.v_slovar(variant.iz_slovarya({"id": "n", "S1": d, "S2": d}))))
