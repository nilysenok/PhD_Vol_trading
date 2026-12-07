"""Ц17ж: 15 вариантов карточки C12 (`kartochki/C12_varianty.json`, ДОП5 раздел 8). Читает только json и реестр; счёт не запускает.
Не зависит от того, посчитана ли карточка: строки реестра карточек C12* из сравнения исключены."""
import copy
import csv
import json
import os
import sys
from pathlib import Path

import pytest

KOREN = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("C_DIAP_SKRIPTY") or str(KOREN / "scripts/diap"))
import c_variant as V  # noqa: E402

PLAN = KOREN / "docs/plany/diap"
NOMERA_S5 = list(range(1001, 1009))
NOMERA_S6 = list(range(1101, 1108))
KONTROLI = {1008, 1106, 1107}
FILE = PLAN / "kartochki/C12_varianty.json"


def _karta():
    return json.loads(FILE.read_text(encoding="utf-8"))


def _po_nomeram():
    return {x["nomer"]: x for x in _karta()["varianty"]}


def _hesh(nomer, mut=None):
    op = copy.deepcopy(_po_nomeram()[nomer]["opisanie"])
    if mut:
        mut(op)
    return V.hash_opisaniya(op)


def _staryj_reestr():
    with open(PLAN / "cel/reestr.csv", encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if not r["kartochka"].startswith("C12")]


def test_nomera_i_strategii():
    v = _karta()["varianty"]
    assert [x["nomer"] for x in v] == NOMERA_S5 + NOMERA_S6
    for x in v:
        assert x["opisanie"]["strategiya"] == ("S5" if x["nomer"] < 1100 else "S6")


def test_vse_normalizuyutsya_hesh_raznye():
    hs = [V.hash_opisaniya(x["opisanie"]) for x in _karta()["varianty"]]
    assert len(hs) == 15 and len(set(hs)) == 15


def test_kontroli_pomecheny_tolko_oni():
    assert {x["nomer"] for x in _karta()["varianty"] if x.get("kontrol")} == KONTROLI
    assert all(x["kontrol"] is True for x in _karta()["varianty"] if "kontrol" in x)


def test_kontrol_hesh_ravny_prezhnim():
    """1008 = № 803 карточки C11, 1106 = № 708 карточки C10: хэш и строка реестра прежние."""
    stroki = _staryj_reestr()
    for nomer, kart, nv in ((1008, "C11", "803"), (1106, "C10", "708")):
        h = _hesh(nomer)
        prezhnie = [r for r in stroki if r["kartochka"] == kart and r["nomer_v_kartochke"] == nv]
        assert prezhnie and {r["hash"] for r in prezhnie} == {h}


def test_ostalnye_ne_sovpadayut_s_prezhnim_reestrom():
    prezhnie = {r["hash"] for r in _staryj_reestr()}
    for x in _karta()["varianty"]:
        if x["nomer"] not in (1008, 1106):
            assert V.hash_opisaniya(x["opisanie"]) not in prezhnie, x["nomer"]


def test_stress_polon():
    k = _karta()
    s5 = [["ss_bez_1pct", ">=", 1.0], ["dolya_bez_1pct", ">=", 0.6], ["ss_bez_5pct", ">=", 0.7], ["sh_god_min", ">", 0]]
    s6 = [["ss_bez_1pct", ">=", 1.0], ["dolya_bez_1pct", ">=", 0.6], ["ss_bez_5pct", ">=", 1.0], ["sh_god_min", ">", 0], ["SS", ">", 1.0]]
    assert k["stress"] == {"S5": s5, "S6": s6}
    assert "bez_korr" not in k
    assert k["dopusk"] == [["R1_sharpe_ew", ">", 0.5], ["R2_sharpe_ew", ">", 0.5], ["R_sharpe_ew", ">", 1.0], ["R_vhodov", ">=", 200]]


def test_polya_po_tablice_dop5():
    op = {n: x["opisanie"] for n, x in _po_nomeram().items()}
    otb = {"shag": "kvartal", "okno_mes": None, "min_mes": 6, "porog": 0.0}
    ves = {"dnej": 20, "predel": None}
    for n in (1001, 1002, 1003, 1007):
        assert op[n]["otbor_bumag"] == otb
    assert op[1004]["otbor_bumag"] == {**otb, "okno_mes": 36}
    assert op[1105]["otbor_bumag"] == {"shag": "kvartal", "okno_mes": 24, "min_mes": 6, "top_k": 12}
    for n in (1002, 1006, 1007):
        assert op[n]["ves_atr"] == ves
    for n in (1003, 1005, 1007):
        assert op[n]["vtoroe"]["ves_pervogo"] == 0.5 and op[n]["vtoroe"]["opisanie"]["cel_atr"] == 0.5
    for n in (1101, 1102, 1104):
        assert op[n]["tf_sobytij"] == "M30"
    for n in (1103, 1104):
        assert op[n]["chast_vyhod"] == {"cel_atr": 0.3, "dolya": 0.5}
    assert op[1102]["vtoroe"]["opisanie"]["top_n"] == 2 and op[1104]["vtoroe"]["opisanie"]["top_n"] == 2
    assert op[1107]["filtr_obem"] == 3.0 and op[1106]["filtr_obem"] == 2.5
    # поля вне таблицы не появляются там, где их нет в записи
    for n, polya in {1001: {"otbor_bumag"}, 1005: {"vtoroe"}, 1006: {"ves_atr"}, 1008: set(), 1103: {"chast_vyhod"}, 1105: {"otbor_bumag"}}.items():
        assert {p for p in V.POLYA_C12 if p in op[n]} | ({"vtoroe"} if "vtoroe" in op[n] and n < 1100 else set()) == polya, n


def test_primechanie_dvuh_otlichij():
    v = _po_nomeram()
    assert "1-го числа" in v[1004]["primechanie"] and "36" in v[1004]["primechanie"]
    assert "24" in v[1105]["primechanie"] and "504" in v[1105]["primechanie"]
    assert [n for n, x in v.items() if "primechanie" in x] == [1004, 1105]


def test_mutaciya_pole_menyaet_hesh():
    """Подложенная ошибка: потеря/смена поля в записи обязана менять хэш (тест не пропустит молча)."""
    assert _hesh(1004) != _hesh(1004, lambda o: o["otbor_bumag"].update(okno_mes=None))
    assert _hesh(1105) != _hesh(1105, lambda o: o["otbor_bumag"].update(top_k=11))
    assert _hesh(1103) != _hesh(1103, lambda o: o.pop("chast_vyhod"))
    assert _hesh(1102) != _hesh(1101)
    with pytest.raises(V.OtkazVarianta):
        _hesh(1001, lambda o: o["otbor_bumag"].update(top_k=3))
