"""Ц17б: поля круга 12 (ДОП5 раздел 1), фразы пакета и шаги соседей (раздел 7), 15 записей раздела 8. Синтетика, настоящих данных и сети нет.
Каталог кода — `C_DIAP_SKRIPTY` (мутации подкладываются в копию каталога): null в каноне; поле принято во `vtoroe`; `chast_vyhod` принят у S5;
хэш без умолчаний поля (min_mes/porog/predel не подставлены)."""
import copy
import csv
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import luchshij_c_tekst as TX  # noqa: E402
import luchshij_c_ustoj as US  # noqa: E402
import c_variant as V  # noqa: E402

REESTR = Path(__file__).resolve().parents[2] / "docs/plany/diap/cel/reestr.csv"
OTB = {"shag": "kvartal", "okno_mes": None, "min_mes": 6, "porog": 0.0}
VES = {"dnej": 20, "predel": None}
B5 = {"strategiya": "S5", "tf": "M10", "rezhim": "proboj", "storony": "long", "okno_vhoda": ["11:00", "17:50"], "filtr_obem": 2.0, "perenos": True,
      "derzhat_dnej": 1, "vremya_vyhoda": "10:30", "vyhod_uroven": False, "podtverzhdenie": True, "urovni": ["R3"], "propusk_indeks": {"rost_pct": 1.5}}
CHAST5 = {"opisanie": {k: v for k, v in B5.items() if k not in ("strategiya", "tf")} | {"cel_atr": 0.5}, "ves_pervogo": 0.5}
B6 = {"strategiya": "S6", "tf": "M10", "rezhim": "proboj", "storony": "long", "okno_vhoda": ["11:00", "17:00"], "otkl_atr": 0.5, "filtr_obem": 2.5,
      "top_n": 4, "perenos": True, "derzhat_dnej": 1, "vremya_vyhoda": "10:00", "vhod_s": "18:00", "vyhod_uroven": False, "vyhod_okno": ["10:00", "10:30"],
      "vtoroe": {"opisanie": {"storony": "long", "otkl_atr": 1.0, "filtr_obem": 2.0, "filtr_rynok": "vyshe", "okno_vhoda": ["10:00", "17:00"],
                              "rezhim": "otskok", "perenos": False, "vremya_vyhoda": "18:00", "vwap": "den", "vyhod_uroven": True}, "ves_pervogo": 1.0}}
CHAST6 = {"cel_atr": 0.3, "dolya": 0.5}
M30 = {"tf_sobytij": "M30"}
TOP2 = {"vtoroe": {**B6["vtoroe"], "opisanie": {**B6["vtoroe"]["opisanie"], "top_n": 2}}}
ZAPIS = {  # раздел 8 ДОП5: № → описание
    1001: {**B5, "otbor_bumag": OTB}, 1002: {**B5, "otbor_bumag": OTB, "ves_atr": VES}, 1003: {**B5, "otbor_bumag": OTB, "vtoroe": CHAST5},
    1004: {**B5, "otbor_bumag": {**OTB, "okno_mes": 36}}, 1005: {**B5, "vtoroe": CHAST5}, 1006: {**B5, "ves_atr": VES},
    1007: {**B5, "otbor_bumag": OTB, "ves_atr": VES, "vtoroe": CHAST5}, 1008: B5,
    1101: {**B6, **M30}, 1102: {**B6, **M30, **TOP2}, 1103: {**B6, "chast_vyhod": CHAST6}, 1104: {**B6, **M30, **TOP2, "chast_vyhod": CHAST6},
    1105: {**B6, "otbor_bumag": {"shag": "kvartal", "okno_mes": 24, "min_mes": 6, "top_k": 12}}, 1106: B6, 1107: {**B6, "filtr_obem": 3.0},
}


def _s5(**p):
    return {"strategiya": "S5", **p}


def _s6(**p):
    return {"strategiya": "S6", **p}


# ---------- хэши и канон ----------

def test_hashi_vsekh_strok_reestra_prezhnie():
    if not REESTR.exists():
        pytest.skip("нет реестра")
    stroki = list(csv.DictReader(REESTR.open(encoding="utf-8")))
    assert stroki and [r["nomer"] for r in stroki if V.hash_opisaniya(json.loads(r["opisanie"])) != r["hash"]] == []


def test_polya_c12_ne_v_prezhnih_perechnyah():
    assert V.POLYA_C12 == ("otbor_bumag", "ves_atr", "tf_sobytij", "chast_vyhod")
    for imya in ("OBSHCHIE", "NOVYE_POLYA", "POLYA_C11"):
        assert not set(V.POLYA_C12) & set(getattr(V, imya))


@pytest.mark.parametrize("imya", V.POLYA_C12)
def test_null_ne_v_kanone_i_hash_prezhnij(imya):
    for op in (B5, B6):
        k = V.normalizovat({**op, imya: None})
        assert imya not in k and k == V.normalizovat(op) and V.hash_opisaniya({**op, imya: None}) == V.hash_opisaniya(op)


def test_kanon_otbor_polnyj_umolchaniya_podstavleny():
    k = V.normalizovat(_s5(otbor_bumag={"shag": "mesyac", "okno_mes": None}))["otbor_bumag"]
    assert k == {"shag": "mesyac", "okno_mes": None, "min_mes": 6, "porog": 0.0} and isinstance(k["porog"], float)
    k = V.normalizovat(_s5(otbor_bumag={"shag": "polgoda", "okno_mes": 24, "top_k": 12}))["otbor_bumag"]
    assert k == {"shag": "polgoda", "okno_mes": 24, "min_mes": 6, "top_k": 12} and "porog" not in k
    assert V.normalizovat(_s5(ves_atr={"dnej": 20}))["ves_atr"] == {"dnej": 20, "predel": None}


def test_kanon_umolchanie_ravno_yavnomu_hash():
    a = V.hash_opisaniya(_s5(otbor_bumag={"shag": "kvartal", "okno_mes": None}))
    assert a == V.hash_opisaniya(_s5(otbor_bumag={"shag": "kvartal", "okno_mes": None, "min_mes": 6, "porog": 0.0}))
    assert a == V.hash_opisaniya(_s5(otbor_bumag={"shag": "kvartal", "okno_mes": None, "min_mes": 6, "porog": 0}))
    assert V.hash_opisaniya(_s5(ves_atr={"dnej": 20})) == V.hash_opisaniya(_s5(ves_atr={"dnej": 20, "predel": None}))
    assert V.hash_opisaniya(_s5(ves_atr={"dnej": 20})) != V.hash_opisaniya(_s5())
    assert a != V.hash_opisaniya(_s5(otbor_bumag={"shag": "kvartal", "okno_mes": None, "porog": 0.5}))  # умолчание не слепляет разные значения


def test_hash_1_i_1_0_odin():
    for a, b in (({"dnej": 20, "predel": 1}, {"dnej": 20.0, "predel": 1.0}),):
        assert V.hash_opisaniya(_s5(ves_atr=a)) == V.hash_opisaniya(_s5(ves_atr=b))
    assert V.hash_opisaniya(_s5(otbor_bumag={"shag": "mesyac", "okno_mes": 12, "porog": 1})) == V.hash_opisaniya(
        _s5(otbor_bumag={"shag": "mesyac", "okno_mes": 12.0, "porog": 1.0}))
    assert V.hash_opisaniya(_s6(chast_vyhod={"cel_atr": 1, "dolya": 0.5})) == V.hash_opisaniya(_s6(chast_vyhod={"cel_atr": 1.0, "dolya": 0.5}))
    assert isinstance(V.normalizovat(_s5(ves_atr={"dnej": 20, "predel": 2}))["ves_atr"]["predel"], float)


def test_kanon_idempotenten():
    for op in ZAPIS.values():
        k = V.normalizovat(op)
        assert V.normalizovat(copy.deepcopy(k)) == k


# ---------- отказы раздела 1 ----------

OTKAZY = [
    _s5(otbor_bumag={"shag": "den", "okno_mes": None}), _s5(otbor_bumag={"shag": "mesyac"}), _s5(otbor_bumag={"okno_mes": None}),
    _s5(otbor_bumag={"shag": "mesyac", "okno_mes": None, "chto": 1}), _s5(otbor_bumag={"shag": "mesyac", "okno_mes": None, "porog": 0.0, "top_k": 3}),
    _s5(otbor_bumag={"shag": "mesyac", "okno_mes": 5, "min_mes": 6}), _s5(otbor_bumag={"shag": "mesyac", "okno_mes": 0}),
    _s5(otbor_bumag={"shag": "mesyac", "okno_mes": 121}), _s5(otbor_bumag={"shag": "mesyac", "okno_mes": None, "min_mes": 0}),
    _s5(otbor_bumag={"shag": "mesyac", "okno_mes": None, "min_mes": 61}), _s5(otbor_bumag={"shag": "mesyac", "okno_mes": None, "top_k": 0}),
    _s5(otbor_bumag={"shag": "mesyac", "okno_mes": None, "top_k": 17}), _s5(otbor_bumag={"shag": "mesyac", "okno_mes": None, "top_k": 1.5}),
    _s5(otbor_bumag={"shag": "mesyac", "okno_mes": None, "porog": float("nan")}), _s5(otbor_bumag="kvartal"), _s5(otbor_bumag={}),
    _s5(otbor_bumag=OTB, dopusk_bumagi={"okno_dnej": 60, "porog": 0.0}),
    _s5(otbor_bumag=OTB, vybor={"kandidaty": [{"filtr_obem": 1.0}, {"filtr_obem": 2.0}], "po": "vse", "okno_dnej": 120, "shag": "mesyac",
                                 "kriterij": "sharp"}),
    _s5(ves_atr={"dnej": 4}), _s5(ves_atr={"dnej": 61}), _s5(ves_atr={"dnej": 20, "predel": 0.9}), _s5(ves_atr={"dnej": 20, "predel": "2"}),
    _s5(ves_atr={"dnej": 20, "chto": 1}), _s5(ves_atr={"predel": 2}), _s5(ves_atr=20),
    _s5(ves_atr=VES, ves="1/N", top_n=3),
    _s5(tf_sobytij="M30"), _s6(tf_sobytij="M30", tf="H1"), _s6(tf_sobytij="M10"), _s6(tf_sobytij=True),
    _s6(tf_sobytij="M30", filtr_obem_vremya={"k": 1.0, "dnej": 20}), _s6(tf_sobytij="M30", sila_po="obem"),
    _s5(chast_vyhod=CHAST6), _s6(chast_vyhod={"cel_atr": 0.3, "dolya": 0.0}), _s6(chast_vyhod={"cel_atr": 0.3, "dolya": 1.0}),
    _s6(chast_vyhod={"cel_atr": 0.0, "dolya": 0.5}), _s6(chast_vyhod={"cel_atr": 0.3}), _s6(chast_vyhod={"cel_atr": 0.3, "dolya": 0.5, "x": 1}),
    _s6(chast_vyhod=0.5),
]


@pytest.mark.parametrize("op", OTKAZY, ids=range(len(OTKAZY)))
def test_otkaz_razdela_1(op):
    with pytest.raises(V.OtkazVarianta):
        V.normalizovat(op)


@pytest.mark.parametrize("imya,znach", [("otbor_bumag", OTB), ("ves_atr", VES), ("chast_vyhod", CHAST6), ("tf_sobytij", "M30")])
def test_pole_vo_vtoroe_i_kandidatah_otkaz(imya, znach):
    vt = {"opisanie": {"storony": "long", imya: znach}, "ves_pervogo": 0.5}
    with pytest.raises(V.OtkazVarianta):
        V.normalizovat(_s6(storony="long", vtoroe=vt))
    with pytest.raises(V.OtkazVarianta):
        V.normalizovat(_s6(vybor={"kandidaty": [{imya: znach}, {"filtr_obem": 2.0}], "po": "vse", "okno_dnej": 120, "shag": "mesyac", "kriterij": "sharp"}))


def test_chast_vyhod_u_s5_otkaz_hot_i_s_vtoroe():
    with pytest.raises(V.OtkazVarianta):
        V.normalizovat({**B5, "chast_vyhod": CHAST6, "vtoroe": CHAST5})


# ---------- 15 записей раздела 8 ----------

def test_15_zapisej_normaliziruyutsya_hashi_raznye():
    assert len(ZAPIS) == 15
    # контроли 1008 (Б5) и 1106 (Б6) — разные стратегии; все 15 хэшей различны
    hashi = {n: V.hash_opisaniya(op) for n, op in ZAPIS.items()}
    assert len(set(hashi.values())) == 15, hashi
    for op in ZAPIS.values():
        V.normalizovat(op)
    assert ZAPIS[1005] != ZAPIS[1008]


def test_b5_sovpadaet_s_reestrom_803():
    if not REESTR.exists():
        pytest.skip("нет реестра")
    hashi = {r["hash"] for r in csv.DictReader(REESTR.open(encoding="utf-8"))}
    assert V.hash_opisaniya(B5) in hashi and V.hash_opisaniya(B6) in hashi


def test_chast5_vmeste_s_otbor_bumag_dopustim():
    k = V.normalizovat(ZAPIS[1003])
    assert k["otbor_bumag"]["shag"] == "kvartal" and k["vtoroe"]["opisanie"]["cel_atr"] == 0.5 and k["dopusk_bumagi"] is None
    k = V.normalizovat(ZAPIS[1007])
    assert {"otbor_bumag", "ves_atr", "vtoroe"} <= set(k)


def test_ves_atr_i_1_n_s_otborom_u_kontrolej():
    assert "ves_atr" not in V.normalizovat(ZAPIS[1008]) and "tf_sobytij" not in V.normalizovat(ZAPIS[1106])


# ---------- фразы ----------

def _tekst(op):
    return " ".join(" ".join(TX.pravila_slovami(V.normalizovat(op))).split())


def test_frazy_chetyreh_poley():
    assert "торгуются только бумаги, где правило в плюсе за прошлую историю" in _tekst(ZAPIS[1001])
    assert "за всю прошлую историю" in _tekst(ZAPIS[1001]) and "за 24 прошлых календарных месяцев" in _tekst(ZAPIS[1105])
    assert "12 бумаг с наибольшей такой суммой" in _tekst(ZAPIS[1105]) and "каждого квартала" in _tekst(ZAPIS[1105])
    assert "доля обратно прошлому разбросу цены" in _tekst(ZAPIS[1002]) and "за 20 прошлых торговых дней" in _tekst(ZAPIS[1002])
    assert "Сигнал по закрытию получаса" in _tekst(ZAPIS[1101])
    assert "половина позиции закрывается после роста на 0,3 ATR" in _tekst(ZAPIS[1103])
    assert "доля 0,33 позиции закрывается после роста на 0,5 ATR" in _tekst(_s6(chast_vyhod={"cel_atr": 0.5, "dolya": 0.33}))


def test_frazy_net_bez_polej():
    for op in (B5, B6):
        t = _tekst(op)
        for s in ("торгуются только", "разбросу цены", "закрытию получаса", "Частичный выход"):
            assert s not in t


def test_frazy_s_predelom_vesa():
    assert "вес не больше 3" in _tekst(_s5(ves_atr={"dnej": 20, "predel": 3}))


def test_pole_vo_vtorom_bez_frazy_otkaz_teksta():
    op = {**V.normalizovat(B6)}
    op["vtoroe"] = {**op["vtoroe"], "opisanie": {**op["vtoroe"]["opisanie"], "ves_atr": VES}}
    with pytest.raises(TX.OtkazTeksta):
        TX.proverit_polya(op)


def test_vse_polya_c12_imeyut_frazu():
    TX.proverit_polya(V.normalizovat(ZAPIS[1007]))
    assert set(V.POLYA_C12) == set(TX.POLYA_C12)


# ---------- соседи ----------

def _sos(op):
    return {(s["parametr"], s["kuda"]) for s in US.sosedi(V.normalizovat(op))}


def _c12(s):
    return {x for x in s if x[0].split(".")[0] in V.POLYA_C12}


def test_sosedi_otbor_okno_null_ne_sdvigaetsya():
    assert _c12(_sos(ZAPIS[1001])) == {("otbor_bumag.shag", "квартал→месяц"), ("otbor_bumag.shag", "квартал→полгода")}


def test_sosedi_otbor_okno_i_top_k_i_shag():
    s = _c12(_sos(ZAPIS[1105]))
    assert s == {("otbor_bumag.okno_mes", "24→12"), ("otbor_bumag.okno_mes", "24→36"), ("otbor_bumag.top_k", "12→11"), ("otbor_bumag.top_k", "12→13"),
                 ("otbor_bumag.shag", "квартал→месяц"), ("otbor_bumag.shag", "квартал→полгода")}


def test_sosedi_granicy_otbrasyvayutsya():
    s = _c12(_sos(_s6(storony="long", otbor_bumag={"shag": "mesyac", "okno_mes": 12, "top_k": 1})))
    assert s == {("otbor_bumag.okno_mes", "12→24"), ("otbor_bumag.top_k", "1→2"), ("otbor_bumag.shag", "месяц→квартал")}
    s = _c12(_sos(_s5(otbor_bumag={"shag": "polgoda", "okno_mes": 6, "top_k": 16})))
    assert ("otbor_bumag.top_k", "16→17") not in s and ("otbor_bumag.okno_mes", "6→-6") not in s and ("otbor_bumag.shag", "полгода→квартал") in s


def test_sosedi_ves_i_chast():
    assert _c12(_sos(ZAPIS[1002])) >= {("ves_atr.dnej", "20→15"), ("ves_atr.dnej", "20→25")}
    s = _c12(_sos(ZAPIS[1103]))
    assert s == {("chast_vyhod.cel_atr", "0,3→0,2"), ("chast_vyhod.cel_atr", "0,3→0,4"), ("chast_vyhod.dolya", "0,5→0,33"), ("chast_vyhod.dolya", "0,5→0,67")}
    assert ("ves_atr.dnej", "5→0") not in _c12(_sos(_s5(ves_atr={"dnej": 5, "predel": None})))


def test_sosedi_tf_sobytij_i_porog_ne_sdvigayutsya():
    assert not [p for p, _ in _sos(ZAPIS[1101]) if p == "tf_sobytij"]
    assert not [p for p, _ in _sos(ZAPIS[1001]) if p.endswith("porog")]


def test_sosedi_bez_novyh_poley_prezhnie_i_opisanie_valid():
    assert not _c12(_sos(B5)) and not _c12(_sos(B6))
    for s in US.sosedi(V.normalizovat(ZAPIS[1105])):
        assert V.hash_opisaniya(s["opisanie"]) == s["hash"]


def test_nazvaniya_sosedej_slovami_str_do_60():
    for op in (ZAPIS[1105], ZAPIS[1002], ZAPIS[1103], ZAPIS[1001]):
        for s in US.sosedi(V.normalizovat(op)):
            if s["parametr"].split(".")[0] in V.POLYA_C12:
                t = TX.opisat_soseda(s["parametr"], s["kuda"])
                assert len(t) <= 60 and "_" not in t and "→" in t
    assert TX.opisat_soseda("otbor_bumag.okno_mes", "24→36") == "Окно отбора бумаг, мес.: 24 → 36"
    assert TX.opisat_soseda("chast_vyhod.dolya", "0,5→0,67") == "Доля частичного выхода: 0,5 → 0,67"
