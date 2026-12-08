"""Ц19ж: 12 вариантов карточки C14 (`kartochki/C14_varianty.json`, сетки `krugi/c14_setka_S5.md`, `c14_setka_S6.md`).
Читает только json и реестр; счёт не запускает. Не зависит от того, посчитана ли карточка: строки реестра C14* исключены."""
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
NOMERA = list(range(1401, 1407)) + list(range(1501, 1507))
KONTROLI = {1406, 1506}
KOLICHESTVO = {1401: 10, 1402: 8, 1403: 7, 1404: 18, 1405: 8, 1406: 9, 1501: 16, 1502: 16, 1503: 16, 1504: 12, 1505: 8, 1506: 9}
HESH = {1401: "c88a9d13a9696b25", 1402: "b82dd6baf5f97d9a", 1403: "f41a189254789b9f", 1404: "68668e0e0f4dff61", 1405: "2aa1935a440abe99",
        1501: "cab3bcbe3737c680", 1502: "3b444e82316cc739", 1503: "1375fec1735aca6d", 1504: "507e555992c81678", 1505: "9dfa9f8596683eea"}
FILE = Path(os.environ.get("C14_VARIANTY_FAJL") or PLAN / "kartochki/C14_varianty.json")  # для мутаций на копии


def _karta():
    return json.loads(FILE.read_text(encoding="utf-8"))


def _po_nomeram():
    return {x["nomer"]: x for x in _karta()["varianty"]}


def _hesh(nomer, mut=None):
    op = copy.deepcopy(_po_nomeram()[nomer]["opisanie"])
    if mut:
        mut(op)
    return V.hash_opisaniya(op)


def _reestr(isklyuchit_c14=True):
    with open(PLAN / "cel/reestr.csv", encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if not (isklyuchit_c14 and (r["kartochka"].startswith("C14") or int(r["krug"]) > 14))]


def test_nomera_i_strategii():
    v = _karta()["varianty"]
    assert [x["nomer"] for x in v] == NOMERA
    for x in v:
        assert x["opisanie"]["strategiya"] == ("S5" if x["nomer"] < 1500 else "S6")
        assert "razmer" not in x["opisanie"]


def test_vse_normalizuyutsya_hesh_raznye():
    hs = [V.hash_opisaniya(x["opisanie"]) for x in _karta()["varianty"]]
    assert len(hs) == 12 and len(set(hs)) == 12


def test_hesh_ravny_zafiksirovannym_v_setkah():
    for n, h in HESH.items():
        assert _hesh(n) == h, n


def test_kontroli_pomecheny_tolko_oni():
    assert {x["nomer"] for x in _karta()["varianty"] if x.get("kontrol")} == KONTROLI
    assert all(x["kontrol"] is True for x in _karta()["varianty"] if "kontrol" in x)


def test_kontrol_hesh_ravny_prezhnim():
    """1406 = № 1202 карточки C13, 1506 = № 1305 карточки C13: хэш и строка реестра прежние."""
    stroki = _reestr()
    for nomer, nv in ((1406, "1202"), (1506, "1305")):
        h = _hesh(nomer)
        prezhnie = [r for r in stroki if r["kartochka"] == "C13" and r["nomer_v_kartochke"] == nv]
        assert prezhnie and {r["hash"] for r in prezhnie} == {h}
    c13 = {x["nomer"]: x["opisanie"] for x in json.loads((PLAN / "kartochki/C13_varianty.json").read_text(encoding="utf-8"))["varianty"]}
    assert _po_nomeram()[1406]["opisanie"] == c13[1202] and _po_nomeram()[1506]["opisanie"] == c13[1305]


def test_ostalnye_ne_sovpadayut_s_prezhnim_reestrom():
    prezhnie = {r["hash"] for r in _reestr()}
    for x in _karta()["varianty"]:
        if x["nomer"] not in KONTROLI:
            assert V.hash_opisaniya(x["opisanie"]) not in prezhnie, x["nomer"]


def test_stress_polon():
    k = _karta()
    s5 = [["ss_bez_1pct", ">=", 1.0], ["dolya_bez_1pct", ">=", 0.6], ["ss_bez_5pct", ">=", 0.7], ["sh_god_min", ">", 0]]
    s6 = [["ss_bez_1pct", ">=", 1.0], ["dolya_bez_1pct", ">=", 0.6], ["ss_bez_5pct", ">=", 1.0], ["sh_god_min", ">", 0], ["SS", ">", 1.0]]
    assert k["stress"] == {"S5": s5, "S6": s6}
    assert "bez_korr" not in k
    assert k["kartochka"] == "C14" and k["krug"] == 14
    assert k["dopusk"] == [["R1_sharpe_ew", ">", 0.5], ["R2_sharpe_ew", ">", 0.5], ["R_sharpe_ew", ">", 1.0], ["R_vhodov", ">=", 200]]


def test_portfel_u_vseh_i_chislo_uchastnikov_ne_bolshe_20():
    op = {n: x["opisanie"] for n, x in _po_nomeram().items()}
    for n, k in KOLICHESTVO.items():
        assert len(op[n]["portfel"]) == k and len(P.uchastniki(op[n])) == k, n
        assert 2 <= k <= 20
        assert len({P.hash_kanona(o) for o in P.uchastniki(op[n])}) == k, n


def test_uchastniki_po_setke():
    op = {n: x["opisanie"] for n, x in _po_nomeram().items()}
    for n in (1401, 1402, 1403, 1404, 1405):
        assert "vhod_s" not in op[n] and op[n]["strategiya"] == "S5"
    assert {z.get("vhod_s") for z in op[1401]["portfel"]} == {None, "18:00", "18:30"}
    assert sum(1 for z in op[1401]["portfel"] if z.get("urovni") == ["R2"]) == 2
    for n, r2 in ((1401, 2), (1402, 2), (1403, 2), (1404, 6), (1405, 2)):  # доля R2-участников (раздел 1 сетки: не больше 1/3)
        assert sum(1 for z in op[n]["portfel"] if z.get("urovni") == ["R2"]) == r2 and r2 * 3 <= len(op[n]["portfel"])
    assert (op[1405]["filtr_obem"], op[1405]["propusk_indeks"], op[1405]["vremya_vyhoda"]) == (1.5, {"rost_pct": 1.0}, "10:40")
    assert {z["otkl_atr"] for z in op[1501]["portfel"]} == {0.4, 0.6} and {z["top_n"] for z in op[1501]["portfel"]} == {3, 5}
    assert {z.get("tf_sobytij") for z in op[1502]["portfel"]} == {None, "M30"}
    assert {z["okno_vhoda"][1] for z in op[1502]["portfel"]} == {"13:00", "16:00"}
    assert {z["okno_vhoda"][1] for z in op[1503]["portfel"]} == {"14:00", "16:00"}
    assert {z["okno_vhoda"][1] for z in op[1504]["portfel"]} == {"13:00", "14:00", "16:00"}
    for z in op[1505]["portfel"]:
        assert (z["top_n"], z["vremya_vyhoda"], z["vyhod_okno"]) == (3, "10:10", None) and "filtr_rynok" not in z["vtoroe"]["opisanie"]
    assert {(z["otkl_atr"], z["filtr_obem"]) for z in op[1505]["portfel"]} == {(a, b) for a in (0.5, 0.7) for b in (2.5, 3.5)}
    for n in (1501, 1502, 1503, 1504):  # у С1–С4 нет центра куба: k 0,5 не встречается
        assert all(z["otkl_atr"] != 0.5 for z in op[n]["portfel"])


def test_mutaciya_pole_menyaet_hesh():
    """Подложенная ошибка: потеря/смена поля или замены обязана менять хэш; запрещённое — отказ."""
    assert _hesh(1401) != _hesh(1401, lambda o: o["portfel"].pop())
    assert _hesh(1402) != _hesh(1402, lambda o: o["portfel"][2].update(vhod_s="18:20"))
    assert _hesh(1403) != _hesh(1403, lambda o: o.update(filtr_obem=2.5))
    assert _hesh(1404) != _hesh(1404, lambda o: o["portfel"][0].update(propusk_indeks={"rost_pct": 0.5}))
    assert _hesh(1405) != _hesh(1405, lambda o: o.update(vremya_vyhoda="10:30"))
    assert _hesh(1501) != _hesh(1501, lambda o: o["portfel"][0].update(top_n=4))
    assert _hesh(1502) != _hesh(1502, lambda o: o["portfel"][-1].update(filtr_obem=2.5))
    with pytest.raises(V.OtkazVarianta):  # потеря tf_sobytij у последнего участника — он совпал с восьмым
        _hesh(1502, lambda o: o["portfel"][-1].pop("tf_sobytij"))
    assert _hesh(1505) != _hesh(1505, lambda o: o["portfel"][0].update(vremya_vyhoda="10:20"))
    assert _hesh(1506) != _hesh(1506, lambda o: o["portfel"][0].update(otkl_atr=0.3))
    with pytest.raises(V.OtkazVarianta):
        _hesh(1401, lambda o: o["portfel"].append({}))  # участник, равный первому
    with pytest.raises(V.OtkazVarianta):
        _hesh(1504, lambda o: o["portfel"][0].update(portfel=[]))
    with pytest.raises(V.OtkazVarianta):
        _hesh(1501, lambda o: o.update(storony="short"))
