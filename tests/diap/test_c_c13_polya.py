"""Ц18б: поле `portfel` (ДОП6 разделы 1, 5). Синтетика, настоящих данных и сети нет.
Каталог кода — `C_DIAP_SKRIPTY` (мутации подкладываются в копию): null в каноне; portfel принят в замене и во `vtoroe`; одинаковые участники приняты."""
import csv
import itertools
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import c_portfel as P  # noqa: E402
import c_variant as V  # noqa: E402

REESTR = Path(__file__).resolve().parents[2] / "docs/plany/diap/cel/reestr.csv"
OTB = {"shag": "kvartal", "okno_mes": None, "min_mes": 6, "porog": 0.0}
B5 = {"strategiya": "S5", "tf": "M10", "rezhim": "proboj", "storony": "long", "okno_vhoda": ["11:00", "17:50"], "filtr_obem": 2.0, "perenos": True,
      "derzhat_dnej": 1, "vremya_vyhoda": "10:30", "vyhod_uroven": False, "podtverzhdenie": True, "urovni": ["R3"], "propusk_indeks": {"rost_pct": 1.5}}
B6 = {"strategiya": "S6", "tf": "M10", "rezhim": "proboj", "storony": "long", "okno_vhoda": ["11:00", "17:00"], "otkl_atr": 0.5, "filtr_obem": 2.5,
      "top_n": 4, "perenos": True, "derzhat_dnej": 1, "vremya_vyhoda": "10:00", "vhod_s": "18:00", "vyhod_uroven": False, "vyhod_okno": ["10:00", "10:30"],
      "vtoroe": {"opisanie": {"storony": "long", "otkl_atr": 1.0, "filtr_obem": 2.0, "filtr_rynok": "vyshe", "okno_vhoda": ["10:00", "17:00"],
                              "rezhim": "otskok", "perenos": False, "vremya_vyhoda": "18:00", "vwap": "den", "vyhod_uroven": True}, "ves_pervogo": 1.0}}
O5 = {**B5, "otbor_bumag": OTB}
G6 = {**B6, "tf_sobytij": "M30", "vtoroe": {**B6["vtoroe"], "opisanie": {**B6["vtoroe"]["opisanie"], "top_n": 2}}}
S1830 = {**B5, "vhod_s": "18:30"}
ZAMENY_1202 = [{"filtr_obem": a, "propusk_indeks": {"rost_pct": b}} for a in (1.5, 2.0, 2.5) for b in (1.0, 1.5, 2.0)]
ZAMENY_1304 = [{"otkl_atr": k, "filtr_obem": v} for k in (0.4, 0.5, 0.6) for v in (2.0, 2.5, 3.0)]
ZAMENY_1305 = [{"otkl_atr": k, "okno_vhoda": ["11:00", e]} for k in (0.4, 0.5, 0.6) for e in ("14:00", "15:00", "16:00")]
RAZDEL5 = {  # № → описание (раздел 5 ДОП6)
    1201: S1830, 1202: {**S1830, "portfel": ZAMENY_1202}, 1203: {**B5, "portfel": [{}, {"vhod_s": "18:30"}]},
    1204: {**O5, "vhod_s": "18:30"},
    1205: {**B5, "portfel": [{"vhod_s": "18:10"}, {"vhod_s": "18:20"}, {"vhod_s": "18:30"}]},
    1206: {**B5, "filtr_obem": 1.5, "propusk_indeks": {"rost_pct": 1.0}, "vremya_vyhoda": "10:40", "vhod_s": "18:30"},
    1207: {**O5, "portfel": [{}, {"vhod_s": "18:30"}]}, 1208: B5,
    1301: {**B6, "okno_vhoda": ["11:00", "15:00"]}, 1302: {**G6, "okno_vhoda": ["11:00", "15:00"]}, 1303: {**G6, "okno_vhoda": ["11:00", "14:00"]},
    1304: {**B6, "portfel": ZAMENY_1304}, 1305: {**B6, "portfel": ZAMENY_1305}, 1306: {**B6, "otkl_atr": 0.6, "filtr_obem": 3.0},
    1307: {**B6, "okno_vhoda": ["11:00", "16:00"]}, 1308: B6,
}
VYBOR = {"kandidaty": [{"filtr_obem": 2.0}, {"filtr_obem": 3.0}], "po": "vse", "okno_dnej": 60, "shag": "mesyac", "kriterij": "sharp"}


def _otkaz(opisanie):
    with pytest.raises(V.OtkazVarianta):
        V.normalizovat(opisanie)


def _s_portfelem(baza, zameny, **dop):
    return {**baza, "portfel": zameny, **dop}


# ---------- хэши и канон ----------
def test_hashi_vsekh_strok_reestra_prezhnie():
    if not REESTR.exists():
        pytest.skip("нет реестра")
    stroki = list(csv.DictReader(REESTR.open(encoding="utf-8")))
    assert stroki and [r["nomer"] for r in stroki if V.hash_opisaniya(json.loads(r["opisanie"])) != r["hash"]] == []


def test_polya_c13_ne_v_prezhnih_perechnyah():
    assert V.POLYA_C13 == ("portfel",)
    for imya in ("OBSHCHIE", "NOVYE_POLYA", "POLYA_C11", "POLYA_C12"):
        assert not set(V.POLYA_C13) & set(getattr(V, imya))


@pytest.mark.parametrize("op", [B5, B6, {"strategiya": "S5"}])
def test_null_ne_v_kanone_i_hash_prezhnij(op):
    k = V.normalizovat({**op, "portfel": None})
    assert "portfel" not in k and k == V.normalizovat(op) and V.hash_opisaniya({**op, "portfel": None}) == V.hash_opisaniya(op)


def test_zamena_ravnaya_baze_pustaya_i_kanon_idempotenten():
    k = V.normalizovat(_s_portfelem(B5, [{}, {"vhod_s": "18:30"}]))
    assert {} in k["portfel"] and {"vhod_s": "18:30"} in k["portfel"] and len(k["portfel"]) == 2
    assert V.normalizovat(k) == k and V.hash_opisaniya(k) == V.hash_opisaniya(_s_portfelem(B5, [{}, {"vhod_s": "18:30"}]))


def test_zamena_so_znacheniem_bazy_stanovitsya_pustoj():
    k = V.normalizovat(_s_portfelem(B5, [{"filtr_obem": 2.0, "vhod_s": "18:30"}, {"filtr_obem": 2.5}]))
    assert {"vhod_s": "18:30"} in k["portfel"] and {"filtr_obem": 2.5} in k["portfel"]


def test_perestanovka_uchastnikov_hash_ne_menyaet():
    zam = ZAMENY_1202
    h0 = V.hash_opisaniya(_s_portfelem(B5, zam))
    for perm in (zam[::-1], zam[3:] + zam[:3]):
        assert V.hash_opisaniya(_s_portfelem(B5, perm)) == h0
    assert V.normalizovat(_s_portfelem(B5, zam[::-1])) == V.normalizovat(_s_portfelem(B5, zam))


def test_1_i_1_0_odin_hash():
    a = _s_portfelem(B5, [{"filtr_obem": 3}, {"filtr_obem": 2.5}])
    b = _s_portfelem(B5, [{"filtr_obem": 3.0}, {"filtr_obem": 2.5}])
    assert V.hash_opisaniya(a) == V.hash_opisaniya(b)


def test_null_v_zamene_vyklyuchaet_pole():
    k = V.normalizovat(_s_portfelem(B6, [{"vhod_s": None}, {}]))
    assert {"vhod_s": None} in k["portfel"] and {} in k["portfel"]
    uch = P.uchastniki(k)
    assert sorted("vhod_s" in u for u in uch) == [False, True]


def test_drugaya_baza_drugoj_hash():
    zam = [{"vhod_s": "18:20"}, {"vhod_s": "18:30"}]
    assert V.hash_opisaniya(_s_portfelem(B5, zam)) != V.hash_opisaniya(_s_portfelem({**B5, "vhod_s": "18:20"}, [{}, {"vhod_s": "18:30"}]))


def test_razmer_verhnego_urovnya_v_kanone_a_u_uchastnikov_1():
    op = _s_portfelem(B5, [{}, {"vhod_s": "18:30"}], razmer=0.5)
    k = V.normalizovat(op)
    assert k["razmer"] == 0.5 and [u["razmer"] for u in P.uchastniki(op)] == [1.0, 1.0]
    assert V.hash_opisaniya(op) != V.hash_opisaniya({**op, "razmer": 1.0})


def test_hash_kanona_sovpadaet_s_hash_opisaniya():
    for op in (B5, B6):
        assert P.hash_kanona(V.normalizovat(op)) == V.hash_opisaniya(op)


# ---------- отказы раздела 1 ----------
@pytest.mark.parametrize("zameny", [{"a": 1}, "ab", ({}, {"vhod_s": "18:30"}), 5, []])
def test_otkaz_ne_spisok(zameny):
    _otkaz(_s_portfelem(B5, zameny))


@pytest.mark.parametrize("k", [1, 21, 25])
def test_otkaz_chislo_uchastnikov_vne_2_20(k):
    _otkaz(_s_portfelem(B5, [{"filtr_obem": 1.0 + i / 10} for i in range(k)]))


def test_granicy_k_2_i_20_dopustimy():
    assert len(V.normalizovat(_s_portfelem(B5, [{"filtr_obem": 1.0 + i / 10} for i in range(20)]))["portfel"]) == 20
    assert len(V.normalizovat(_s_portfelem(B5, [{}, {"filtr_obem": 3.0}]))["portfel"]) == 2


@pytest.mark.parametrize("z", [5, "x", None, [1], ("a",)])
def test_otkaz_zamena_ne_slovar(z):
    _otkaz(_s_portfelem(B5, [{}, z]))


@pytest.mark.parametrize("pole,znach", [("v", 1), ("strategiya", "S5"), ("tf", "M10"), ("razmer", 0.5), ("portfel", [{}, {"filtr_obem": 3.0}]),
                                        ("vybor", VYBOR), ("dopusk_bumagi", {"okno_dnej": 60, "porog": 0.0}), ("predel_ubytka_dnya_pct", 3.0)])
def test_otkaz_zapreshchennoe_pole_v_zamene(pole, znach):
    _otkaz(_s_portfelem(B5, [{}, {pole: znach}]))
    _otkaz(_s_portfelem(B5, [{"filtr_obem": 3.0}, {pole: znach}]))


@pytest.mark.parametrize("pole,znach", [("vybor", VYBOR), ("dopusk_bumagi", {"okno_dnej": 60, "porog": 0.0}), ("predel_ubytka_dnya_pct", 3.0)])
def test_otkaz_u_bazy_vybor_dopusk_predel_dnya(pole, znach):
    _otkaz(_s_portfelem({**B5, pole: znach}, [{}, {"filtr_obem": 3.0}]))


def test_baza_s_vyborom_bez_portfelya_normalizuetsya():
    assert V.normalizovat({**B5, "vybor": VYBOR})["vybor"] is not None


def test_otkaz_vlozhennyj_portfel_vo_vtoroe_i_vybor():
    vt = {"opisanie": {**B6["vtoroe"]["opisanie"], "portfel": [{}, {"otkl_atr": 0.9}]}, "ves_pervogo": 1.0}
    _otkaz({**B6, "vtoroe": vt})
    _otkaz({**B6, "vtoroe": {**vt, "opisanie": {**vt["opisanie"], "portfel": None}}})
    _otkaz(_s_portfelem(B6, [{}, {"vtoroe": vt}]))
    _otkaz({**B5, "vybor": {**VYBOR, "kandidaty": [{"portfel": [{}, {"filtr_obem": 3.0}]}, {"filtr_obem": 3.0}]}})


def test_vtoroe_v_zamene_zadayotsya_celikom_i_dopustimo():
    vt = {"opisanie": {**B6["vtoroe"]["opisanie"], "otkl_atr": 0.9}, "ves_pervogo": 1.0}
    k = V.normalizovat(_s_portfelem(B6, [{}, {"vtoroe": vt}]))
    assert any("vtoroe" in z for z in k["portfel"]) and {} in k["portfel"]
    assert {"vtoroe": None} in V.normalizovat(_s_portfelem(B6, [{}, {"vtoroe": None}]))["portfel"]


def test_otkaz_storony_ne_long():
    _otkaz(_s_portfelem({**B5, "storony": "obe"}, [{}, {"filtr_obem": 3.0}]))
    _otkaz(_s_portfelem(B5, [{}, {"storony": "obe"}]))
    _otkaz(_s_portfelem(B5, [{"storony": "obe"}, {"storony": "obe", "filtr_obem": 3.0}]))


def test_otkaz_uchastnik_ne_normalizuetsya():
    _otkaz(_s_portfelem(B5, [{}, {"filtr_obem": -1.0}]))
    _otkaz(_s_portfelem(B5, [{}, {"neizvestnoe": 1}]))
    _otkaz(_s_portfelem(B5, [{}, {"vhod_s": "25:61"}]))


def test_otkaz_dva_odinakovyh_uchastnika():
    _otkaz(_s_portfelem(B5, [{}, {}]))
    _otkaz(_s_portfelem(B5, [{"filtr_obem": 2.0}, {}]))  # 2.0 — значение базы
    _otkaz(_s_portfelem(B5, [{"filtr_obem": 3}, {"filtr_obem": 3.0}]))  # 3 и 3.0 — один хэш
    _otkaz(_s_portfelem(B5, [{"vhod_s": "18:30"}, {"vhod_s": "18:30"}, {"vhod_s": "18:10"}]))


# ---------- раздел 5 ----------
def test_16_opisanij_normalizuyutsya_hashi_raznye():
    assert sorted(RAZDEL5) == [*range(1201, 1209), *range(1301, 1309)]
    hashi = {n: V.hash_opisaniya(op) for n, op in RAZDEL5.items()}
    assert len(set(hashi.values())) == 16
    for n in (1202, 1203, 1205, 1207, 1304, 1305):
        k = V.normalizovat(RAZDEL5[n])
        assert V.normalizovat(k) == k and "portfel" in k
    for n in set(RAZDEL5) - {1202, 1203, 1205, 1207, 1304, 1305}:
        assert "portfel" not in V.normalizovat(RAZDEL5[n])


def test_kolichestvo_uchastnikov_portfelej():
    assert {n: len(V.normalizovat(RAZDEL5[n])["portfel"]) for n in (1202, 1203, 1205, 1207, 1304, 1305)} == \
        {1202: 9, 1203: 2, 1205: 3, 1207: 2, 1304: 9, 1305: 9}


def test_uchastniki_1202_devyat_s_hashami_odinochnyh():
    uch = P.uchastniki(RAZDEL5[1202])
    odinochnye = {V.hash_opisaniya({**S1830, **z}) for z in ZAMENY_1202}
    assert len(uch) == 9 and {P.hash_kanona(u) for u in uch} == odinochnye and len(odinochnye) == 9
    assert all("portfel" not in u and u["razmer"] == 1.0 and u["vhod_s"] == "18:30" for u in uch)


def test_uchastniki_1205_baza_bez_vhod_s_ne_uchastnik():
    uch = P.uchastniki(RAZDEL5[1205])
    assert sorted(u["vhod_s"] for u in uch) == ["18:10", "18:20", "18:30"]
    assert {P.hash_kanona(u) for u in uch} == {V.hash_opisaniya({**B5, "vhod_s": s}) for s in ("18:10", "18:20", "18:30")}


def test_uchastniki_1203_pervyj_ravnyj_baze():
    h = {P.hash_kanona(u) for u in P.uchastniki(RAZDEL5[1203])}
    assert h == {V.hash_opisaniya(B5), V.hash_opisaniya({**B5, "vhod_s": "18:30"})}


def test_uchastniki_bez_portfelya_otkaz():
    with pytest.raises(V.OtkazVarianta):
        P.uchastniki(B5)


def test_uchastniki_poryadok_kanona_ne_zavisit_ot_perestanovki():
    a = P.uchastniki(_s_portfelem(B5, ZAMENY_1202))
    b = P.uchastniki(_s_portfelem(B5, ZAMENY_1202[::-1]))
    assert [P.hash_kanona(u) for u in a] == [P.hash_kanona(u) for u in b]


def test_perebor_perestanovok_malogo_portfelya():
    zam = [{"vhod_s": "18:10"}, {"vhod_s": "18:20"}, {"vhod_s": "18:30"}, {}]
    hashi = {V.hash_opisaniya(_s_portfelem(B5, list(p))) for p in itertools.permutations(zam)}
    assert len(hashi) == 1
