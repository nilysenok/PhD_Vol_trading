"""Ц18ж: 16 вариантов карточки C13 (`kartochki/C13_varianty.json`, ДОП6 раздел 5). Читает только json и реестр; счёт не запускает.
Не зависит от того, посчитана ли карточка: строки реестра карточек C13* из сравнения исключены."""
import copy
import csv
import json
import os
import sys
from pathlib import Path

import pytest

KOREN = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("C_DIAP_SKRIPTY") or str(KOREN / "scripts/diap"))
import c_portfel as P  # noqa: E402
import c_variant as V  # noqa: E402

PLAN = KOREN / "docs/plany/diap"
NOMERA_S5 = list(range(1201, 1209))
NOMERA_S6 = list(range(1301, 1309))
KONTROLI = {1208, 1308}
KOLICHESTVO = {1202: 9, 1203: 2, 1205: 3, 1207: 2, 1304: 9, 1305: 9}
FILE = Path(os.environ.get("C13_VARIANTY_FAJL") or PLAN / "kartochki/C13_varianty.json")  # для мутаций на копии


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
        return [r for r in csv.DictReader(f) if not r["kartochka"].startswith("C13")]


def _hashi_uchastnikov(nomer):
    return [P.hash_kanona(o) for o in P.uchastniki(_po_nomeram()[nomer]["opisanie"])]


def test_nomera_i_strategii():
    v = _karta()["varianty"]
    assert [x["nomer"] for x in v] == NOMERA_S5 + NOMERA_S6
    for x in v:
        assert x["opisanie"]["strategiya"] == ("S5" if x["nomer"] < 1300 else "S6")
        assert "razmer" not in x["opisanie"]


def test_vse_normalizuyutsya_hesh_raznye():
    hs = [V.hash_opisaniya(x["opisanie"]) for x in _karta()["varianty"]]
    assert len(hs) == 16 and len(set(hs)) == 16


def test_kontroli_pomecheny_tolko_oni():
    assert {x["nomer"] for x in _karta()["varianty"] if x.get("kontrol")} == KONTROLI
    assert all(x["kontrol"] is True for x in _karta()["varianty"] if "kontrol" in x)


def test_kontrol_hesh_ravny_prezhnim():
    """1208 = № 803 карточки C11, 1308 = № 708 карточки C10: хэш и строка реестра прежние."""
    stroki = _staryj_reestr()
    for nomer, kart, nv in ((1208, "C11", "803"), (1308, "C10", "708")):
        h = _hesh(nomer)
        prezhnie = [r for r in stroki if r["kartochka"] == kart and r["nomer_v_kartochke"] == nv]
        assert prezhnie and {r["hash"] for r in prezhnie} == {h}


def test_ostalnye_ne_sovpadayut_s_prezhnim_reestrom():
    prezhnie = {r["hash"] for r in _staryj_reestr()}
    for x in _karta()["varianty"]:
        if x["nomer"] not in KONTROLI:
            assert V.hash_opisaniya(x["opisanie"]) not in prezhnie, x["nomer"]


def test_stress_polon():
    k = _karta()
    s5 = [["ss_bez_1pct", ">=", 1.0], ["dolya_bez_1pct", ">=", 0.6], ["ss_bez_5pct", ">=", 0.7], ["sh_god_min", ">", 0]]
    s6 = [["ss_bez_1pct", ">=", 1.0], ["dolya_bez_1pct", ">=", 0.6], ["ss_bez_5pct", ">=", 1.0], ["sh_god_min", ">", 0], ["SS", ">", 1.0]]
    assert k["stress"] == {"S5": s5, "S6": s6}
    assert "bez_korr" not in k
    assert k["kartochka"] == "C13" and k["krug"] == 13
    assert k["dopusk"] == [["R1_sharpe_ew", ">", 0.5], ["R2_sharpe_ew", ">", 0.5], ["R_sharpe_ew", ">", 1.0], ["R_vhodov", ">=", 200]]


def test_portfel_tolko_u_shesti_i_chislo_uchastnikov():
    op = {n: x["opisanie"] for n, x in _po_nomeram().items()}
    assert {n for n, o in op.items() if "portfel" in o} == set(KOLICHESTVO)
    for n, k in KOLICHESTVO.items():
        assert len(op[n]["portfel"]) == k and len(P.uchastniki(op[n])) == k, n
        assert len(set(_hashi_uchastnikov(n))) == k, n


def test_uchastniki_sovpadayut_s_odinochnymi_opisaniyami():
    """Участник = обычное описание со своим хэшем: 1205 (18:30) = 1201; 1203 = {1208, 1201}; у 1207 отбор бумаг как у 1204."""
    h = {n: _hesh(n) for n in (1201, 1208, 1204)}
    assert h[1201] in _hashi_uchastnikov(1205)
    assert set(_hashi_uchastnikov(1203)) == {h[1208], h[1201]}
    assert h[1201] in _hashi_uchastnikov(1202)  # центр 1202 = 1201: объём 2,0, рост 1,5, вход 18:30
    kontrol_otbor = {"shag": "kvartal", "okno_mes": None, "min_mes": 6, "porog": 0.0}
    for ok in P.uchastniki(_po_nomeram()[1207]["opisanie"]):
        assert ok["otbor_bumag"] == V.normalizovat({**_po_nomeram()[1204]["opisanie"]})["otbor_bumag"] == kontrol_otbor


def test_polya_po_tablice_dop6():
    op = {n: x["opisanie"] for n, x in _po_nomeram().items()}
    assert op[1201]["vhod_s"] == "18:30" and op[1204]["vhod_s"] == "18:30" and "otbor_bumag" in op[1204]
    assert (op[1206]["filtr_obem"], op[1206]["propusk_indeks"], op[1206]["vremya_vyhoda"], op[1206]["vhod_s"]) == (1.5, {"rost_pct": 1.0}, "10:40", "18:30")
    assert "vhod_s" not in op[1205] and [z["vhod_s"] for z in op[1205]["portfel"]] == ["18:10", "18:20", "18:30"]
    assert op[1202]["vhod_s"] == "18:30" and {(z["filtr_obem"], z["propusk_indeks"]["rost_pct"]) for z in op[1202]["portfel"]} == \
        {(a, b) for a in (1.5, 2.0, 2.5) for b in (1.0, 1.5, 2.0)}
    assert op[1301]["okno_vhoda"] == ["11:00", "15:00"] and op[1302]["okno_vhoda"] == ["11:00", "15:00"] and op[1303]["okno_vhoda"] == ["11:00", "14:00"]
    for n in (1302, 1303):
        assert op[n]["tf_sobytij"] == "M30" and op[n]["vtoroe"]["opisanie"]["top_n"] == 2
    assert "tf_sobytij" not in op[1301] and "top_n" not in op[1301]["vtoroe"]["opisanie"]
    assert {(z["otkl_atr"], z["filtr_obem"]) for z in op[1304]["portfel"]} == {(a, b) for a in (0.4, 0.5, 0.6) for b in (2.0, 2.5, 3.0)}
    assert {(z["otkl_atr"], z["okno_vhoda"][1]) for z in op[1305]["portfel"]} == {(a, e) for a in (0.4, 0.5, 0.6) for e in ("14:00", "15:00", "16:00")}
    assert op[1305]["okno_vhoda"] == ["11:00", "17:00"]
    assert (op[1306]["otkl_atr"], op[1306]["filtr_obem"]) == (0.6, 3.0) and op[1307]["okno_vhoda"] == ["11:00", "16:00"]


def test_primechanie_chetyreh_otlichij():
    v = _po_nomeram()
    assert [n for n, x in v.items() if "primechanie" in x] == [1202, 1203, 1205, 1207]
    for n in (1202, 1203, 1205, 1207):
        assert "взаимозачёта" in v[n]["primechanie"] and "ДОП6" in v[n]["primechanie"]


def test_mutaciya_pole_menyaet_hesh():
    """Подложенная ошибка: потеря/смена поля или замены обязана менять хэш; запрещённое — отказ."""
    assert _hesh(1202) != _hesh(1202, lambda o: o["portfel"].pop())
    assert _hesh(1205) != _hesh(1205, lambda o: o["portfel"][0].update(vhod_s="18:15"))
    assert _hesh(1203) != _hesh(1203, lambda o: o.update(filtr_obem=2.5))  # другая база при тех же заменах — другой хэш
    with pytest.raises(V.OtkazVarianta):
        _hesh(1203, lambda o: o.update(vhod_s="18:30"))  # база уже со входом 18:30 — участники совпали
    assert _hesh(1304) != _hesh(1304, lambda o: o["portfel"][0].update(otkl_atr=0.3))
    assert _hesh(1207) != _hesh(1207, lambda o: o.pop("otbor_bumag"))
    assert _hesh(1303) != _hesh(1302)
    with pytest.raises(V.OtkazVarianta):
        _hesh(1203, lambda o: o["portfel"].append({}))  # участник, равный первому
    with pytest.raises(V.OtkazVarianta):
        _hesh(1202, lambda o: o["portfel"][0].update(portfel=[]))
    with pytest.raises(V.OtkazVarianta):
        _hesh(1304, lambda o: o.update(storony="short"))
