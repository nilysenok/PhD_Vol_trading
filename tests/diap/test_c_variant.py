"""Ц2а, Т2.12: описание варианта — канон, хэш, отказы (контракт C_KONTRAKT.md, раздел 2.2).

Мутация: хэш без подстановки умолчаний — тест «порядок и умолчания» обязан упасть.
"""
import copy
import os
import sys
from pathlib import Path

import pytest

KOREN = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("C_SKRIPTY", str(KOREN / "scripts/diap")))
import c_variant as V  # noqa: E402

S5_POLNOE = {
    "v": 1, "strategiya": "S5", "tf": "H1", "rezhim": "otskok", "storony": "obe", "perenos": False,
    "okno_vhoda": ["10:00", "17:00"], "vremya_vyhoda": "18:00", "vyhod_uroven": True, "maks_barov": None,
    "stop_atr": None, "cel_atr": None, "filtr_obem": None, "filtr_rynok": None, "filtr_trend": None,
    "rynok_sma": 200, "trend_sma": 200, "top_n": None, "ves": "1/17", "dopusk_bumagi": None, "vybor": None,
    "urovni": ["S1", "R1"], "podtverzhdenie": True,
    "derzhat_dnej": None, "filtr_shirina": None, "razmer": 1.0,  # Ц4: перечень полей дополнен (раздел 8 контракта)
}


def test_poryadok_klyuchej_i_umolchaniya_ne_menyayut_hash():
    korotko = {"strategiya": "S5"}
    perevernut = dict(reversed(list(S5_POLNOE.items())))
    assert V.hash_opisaniya(korotko) == V.hash_opisaniya(S5_POLNOE) == V.hash_opisaniya(perevernut)
    assert V.normalizovat(korotko) == S5_POLNOE
    assert len(V.hash_opisaniya(korotko)) == 16
    assert V.hash_opisaniya({"strategiya": "S5"}) != V.hash_opisaniya({"strategiya": "S6"})


def test_umolchaniya_s6():
    k = V.normalizovat({"strategiya": "S6"})
    assert k["vwap"] == "den" and k["otkl_atr"] == 1.0 and "urovni" not in k and "podtverzhdenie" not in k


def test_odin_i_odin_tochka_nol_odin_hash():
    for pole, a, b in (("stop_atr", 1, 1.0), ("cel_atr", 2, 2.0), ("filtr_obem", 1, 1.0)):
        assert V.hash_opisaniya({"strategiya": "S5", pole: a}) == V.hash_opisaniya({"strategiya": "S5", pole: b})
        assert isinstance(V.normalizovat({"strategiya": "S5", pole: a})[pole], float)
    assert V.hash_opisaniya({"strategiya": "S6", "otkl_atr": 1}) == V.hash_opisaniya({"strategiya": "S6", "otkl_atr": 1.0})
    assert V.hash_opisaniya({"strategiya": "S5", "maks_barov": 3}) == V.hash_opisaniya({"strategiya": "S5", "maks_barov": 3.0})
    k = V.normalizovat({"strategiya": "S5", "maks_barov": 3.0, "rynok_sma": 100.0, "top_n": 5.0})
    assert isinstance(k["maks_barov"], int) and isinstance(k["rynok_sma"], int) and isinstance(k["top_n"], int)
    d = V.normalizovat({"strategiya": "S5", "dopusk_bumagi": {"okno_dnej": 20, "porog": 0}})
    assert d["dopusk_bumagi"] == {"okno_dnej": 20, "porog": 0.0} and isinstance(d["dopusk_bumagi"]["porog"], float)


def test_raznye_znacheniya_raznyj_hash():
    h = {V.hash_opisaniya({"strategiya": "S5", **x}) for x in (
        {}, {"rezhim": "proboj"}, {"stop_atr": 1}, {"stop_atr": 2}, {"perenos": True}, {"urovni": ["P"]})}
    assert len(h) == 6


def test_urovni_v_kanonicheskom_poryadke():
    a = V.normalizovat({"strategiya": "S5", "urovni": ["R2", "S1", "P"]})
    assert a["urovni"] == ["S1", "P", "R2"]
    assert V.hash_opisaniya({"strategiya": "S5", "urovni": ["R1", "S1"]}) == V.hash_opisaniya({"strategiya": "S5"})


def test_idempotentnost_i_vhod_ne_menyaetsya():
    vh = {"strategiya": "S6", "stop_atr": 1, "vybor": {"kandidaty": [{"otkl_atr": 1}, {"otkl_atr": 2, "vwap": "ned"}],
                                                      "po": "bumaga", "okno_dnej": 60, "shag": "mesyac", "kriterij": "sharp"}}
    kopiya = copy.deepcopy(vh)
    k = V.normalizovat(vh)
    assert vh == kopiya and V.normalizovat(k) == k and V.hash_opisaniya(k) == V.hash_opisaniya(vh)
    assert k["vybor"]["kandidaty"][0] == {"otkl_atr": 1.0}


NEPRAVILNYE = [
    {},
    {"strategiya": "S7"},
    {"strategiya": "S5", "neizvestnoe": 1},
    {"strategiya": "S5", "vwap": "den"},          # чужое поле S6
    {"strategiya": "S5", "otkl_atr": 1.0},
    {"strategiya": "S6", "urovni": ["P"]},        # чужое поле S5
    {"strategiya": "S6", "podtverzhdenie": True},
    {"strategiya": "S5", "tf": "H2"},
    {"strategiya": "S5", "rezhim": "otbit"},
    {"strategiya": "S5", "storony": "short"},
    {"strategiya": "S5", "v": 2},
    {"strategiya": "S5", "perenos": 1},
    {"strategiya": "S5", "okno_vhoda": ["10:00"]},
    {"strategiya": "S5", "okno_vhoda": ["25:00", "26:00"]},
    {"strategiya": "S5", "okno_vhoda": ["17:00", "10:00"]},
    {"strategiya": "S5", "vremya_vyhoda": "18"},
    {"strategiya": "S5", "maks_barov": 0},
    {"strategiya": "S5", "maks_barov": 1.5},
    {"strategiya": "S5", "stop_atr": 0},
    {"strategiya": "S5", "stop_atr": -1},
    {"strategiya": "S5", "stop_atr": True},
    {"strategiya": "S5", "cel_atr": "1"},
    {"strategiya": "S5", "filtr_obem": float("nan")},
    {"strategiya": "S5", "filtr_rynok": "nizhe"},
    {"strategiya": "S5", "filtr_trend": "x"},
    {"strategiya": "S5", "rynok_sma": 75},
    {"strategiya": "S5", "trend_sma": True},
    {"strategiya": "S5", "top_n": 0},
    {"strategiya": "S5", "top_n": 18},
    {"strategiya": "S5", "ves": "1/2"},
    {"strategiya": "S5", "ves": "1/N"},            # 1/N без top_n
    {"strategiya": "S5", "dopusk_bumagi": {"okno_dnej": 19, "porog": 0}},
    {"strategiya": "S5", "dopusk_bumagi": {"okno_dnej": 20}},
    {"strategiya": "S5", "urovni": []},
    {"strategiya": "S5", "urovni": ["R4"]},
    {"strategiya": "S5", "urovni": ["P", "P"]},
    {"strategiya": "S5", "podtverzhdenie": "da"},
    {"strategiya": "S6", "vwap": "god"},
    {"strategiya": "S6", "otkl_atr": 0},
    {"strategiya": "S5", "vybor": {"kandidaty": [{}], "po": "vse", "okno_dnej": 60, "shag": "god", "kriterij": "sharp"}},
    {"strategiya": "S5", "vybor": {"kandidaty": [{}] * 21, "po": "vse", "okno_dnej": 60, "shag": "god", "kriterij": "sharp"}},
    {"strategiya": "S5", "vybor": {"kandidaty": [{}, {"top_n": 3}], "po": "vse", "okno_dnej": 60, "shag": "god", "kriterij": "sharp"}},
    {"strategiya": "S5", "vybor": {"kandidaty": [{}, {"tf": "M10"}], "po": "vse", "okno_dnej": 60, "shag": "god", "kriterij": "sharp"}},
    {"strategiya": "S5", "vybor": {"kandidaty": [{}, {"vwap": "ned"}], "po": "vse", "okno_dnej": 60, "shag": "god", "kriterij": "sharp"}},
    {"strategiya": "S5", "vybor": {"kandidaty": [{}, {"stop_atr": -1}], "po": "vse", "okno_dnej": 60, "shag": "god", "kriterij": "sharp"}},
    {"strategiya": "S5", "vybor": {"kandidaty": [{}, {}], "po": "vse", "okno_dnej": 59, "shag": "god", "kriterij": "sharp"}},
    {"strategiya": "S5", "vybor": {"kandidaty": [{}, {}], "po": "kazhdyj", "okno_dnej": 60, "shag": "god", "kriterij": "sharp"}},
    {"strategiya": "S5", "vybor": {"kandidaty": [{}, {}], "po": "vse", "okno_dnej": 60, "shag": "nedelya", "kriterij": "sharp"}},
    {"strategiya": "S5", "vybor": {"kandidaty": [{}, {}], "po": "vse", "okno_dnej": 60, "shag": "god", "kriterij": "pnl"}},
    {"strategiya": "S5", "vybor": {"kandidaty": [{}, {}], "po": "vse", "okno_dnej": 60, "shag": "god"}},
]


@pytest.mark.parametrize("opisanie", NEPRAVILNYE, ids=range(len(NEPRAVILNYE)))
def test_otkaz(opisanie):
    with pytest.raises(V.OtkazVarianta):
        V.normalizovat(opisanie)
    with pytest.raises(V.OtkazVarianta):
        V.hash_opisaniya(opisanie)


def test_zamena_normaliziruetsya_vmeste_s_bazoj():
    baza = {"strategiya": "S5", "ves": "1/N", "top_n": 4}
    ok = dict(baza, vybor={"kandidaty": [{"stop_atr": 1}, {"stop_atr": 1.0, "rezhim": "proboj"}], "po": "vse",
                           "okno_dnej": 60, "shag": "god", "kriterij": "summa"})
    k = V.normalizovat(ok)
    assert k["vybor"]["kandidaty"] == [{"stop_atr": 1.0}, {"stop_atr": 1.0, "rezhim": "proboj"}]
    # S6-замена в S5-базе — чужое поле только вместе с базой; замена с одним `stop_atr` допустима
    plohaya = dict(baza, vybor={"kandidaty": [{"stop_atr": 1}, {"otkl_atr": 2}], "po": "vse", "okno_dnej": 60,
                                "shag": "god", "kriterij": "summa"})
    with pytest.raises(V.OtkazVarianta):
        V.normalizovat(plohaya)


def test_isklyuchenie_nasledniki():
    assert issubclass(V.OtkazVarianta, ValueError)
