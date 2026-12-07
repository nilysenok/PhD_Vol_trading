"""Ц13в: поля `propusk_indeks`, `propusk_pered_pereryvom`, `predel_ubytka_dnya_pct` (C_KONTRAKT_DOP4.md, разделы 1–3; раздел 12 главнее).

Настоящие модули Ц2 и `c_propuski`; данные — синтетика; `ind_izm` строится руками (столбец листа б). Каталог модулей — C_DIAP_SKRIPTY.
Календарь K (по 3 часовых бара в день): пн 01.03, вт 02.03, чт 04.03, пт 05.03, пн 08.03, вт 09.03, ср 10.03, чт 11.03, пн 15.03, вт 16.03 —
перерывы после k = 1 (2 дня), 3 (3 дня), 7 (4 дня), последний день k = 9. Таблица `PERED` написана руками, не выводится кодом.
Мутации (копии каталога): `≤` вместо `<` у `rost_pct` / `≥` вместо `>` у `porog_pct`; NaN пропускает вход; запрет по бару решения;
g от дня решения; g = 3 как g = 2; календарь бумаги вместо общего; последний день — ложь; `null` в каноне; ключ вне списка допускается.
"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_dvizhok as D  # noqa: E402
import c_ispolnenie as E  # noqa: E402
import c_otbor as O  # noqa: E402
import c_posle as P  # noqa: E402
import c_propuski as PR  # noqa: E402
import c_signaly as S  # noqa: E402
import c_variant as V  # noqa: E402
import test_c_c4 as C4  # noqa: E402

REESTR = Path(__file__).resolve().parents[2] / "docs/plany/diap/cel/reestr.csv"
DNI = ["2021-03-01", "2021-03-02", "2021-03-04", "2021-03-05", "2021-03-08", "2021-03-09", "2021-03-10", "2021-03-11", "2021-03-15",
       "2021-03-16"]
T, F = True, False
PERED = {2: [F, T, F, T, F, F, F, T, F, T], 3: [F, F, F, T, F, F, F, T, F, T], 4: [F, F, F, F, F, F, F, T, F, T]}
OP = {"strategiya": "S6", "perenos": True, "vyhod_uroven": False}


@pytest.fixture(autouse=True)
def _svoi_moduli(monkeypatch):
    for imya, m in (("c_variant", V), ("c_signaly", S), ("c_ispolnenie", E), ("c_dvizhok", D), ("c_otbor", O), ("c_posle", P),
                    ("c_propuski", PR)):
        monkeypatch.setitem(sys.modules, imya, m)


def vremya(dni, chasy=(10, 11, 12)):
    return [f"{d} {h:02d}:00" for d in dni for h in chasy]


def lenta(dni, c=None, chasy=(10, 11, 12), **extra):
    vr = vremya(dni, chasy)
    c = np.full(len(vr), 100.0) if c is None else np.asarray(c, float)
    return C4.kadry(vr, c, c, **extra)


def pozicii(dfs, op, spec):
    """Ядро по готовым событиям: spec — {бумага: {индекс бара решения: (знак, сила)}}."""
    r = C4.rynok_iz(dfs)
    poz, _ = E.pozicii(r, op, {tk: C4.ev(len(d), spec.get(tk)) for tk, d in dfs.items()})
    return poz


def vhod(poz):
    nz = np.flatnonzero(poz)
    return int(nz[0]) if len(nz) else None


# ---------- описание: канон, отказы, хэши ----------

def test_umolchanie_v_kanon_ne_pishetsya_null_ne_menyaet_hash():
    baza = V.normalizovat({"strategiya": "S6"})
    nuli = {"propusk_indeks": None, "propusk_pered_pereryvom": None, "predel_ubytka_dnya_pct": None}
    assert not set(V.POLYA_C11) & set(baza)
    assert V.normalizovat({"strategiya": "S6", **nuli}) == baza
    assert V.hash_opisaniya({"strategiya": "S6", **nuli}) == V.hash_opisaniya({"strategiya": "S6"})
    assert not set(V.POLYA_C11) & set(V.OBSHCHIE) and not set(V.POLYA_C11) & set(V.NOVYE_POLYA)


def test_hashi_vsekh_strok_reestra_prezhnie():
    if not REESTR.exists():
        pytest.skip("нет реестра")
    stroki = list(csv.DictReader(REESTR.open(encoding="utf-8")))
    assert stroki and [r["nomer"] for r in stroki if V.hash_opisaniya(json.loads(r["opisanie"])) != r["hash"]] == []


def test_kanon_pishet_tolko_zadannye_klyuchi_i_idempotenten():
    for s in ({"porog_pct": -1.5}, {"rost_pct": 1}, {"porog_pct": -1, "rost_pct": 2.5}):
        k = V.normalizovat({"strategiya": "S5", "propusk_indeks": s})
        assert k["propusk_indeks"] == {a: float(b) for a, b in s.items()} and V.normalizovat(k) == k
    k = V.normalizovat({"strategiya": "S6", "propusk_pered_pereryvom": 3, "predel_ubytka_dnya_pct": 2})
    assert k["propusk_pered_pereryvom"] == 3 and isinstance(k["propusk_pered_pereryvom"], int) and k["predel_ubytka_dnya_pct"] == 2.0
    assert V.normalizovat(k) == k
    hashi = {V.hash_opisaniya({"strategiya": "S6", "propusk_pered_pereryvom": g}) for g in (2, 3, 4)}
    assert len(hashi) == 3 and V.hash_opisaniya({"strategiya": "S6"}) not in hashi
    assert V.hash_opisaniya({"strategiya": "S6", "propusk_indeks": {"porog_pct": -1.5}}) != \
        V.hash_opisaniya({"strategiya": "S6", "propusk_indeks": {"rost_pct": -1.5}})


@pytest.mark.parametrize("pole", [
    {"propusk_indeks": {}}, {"propusk_indeks": {"drugoe": 1}}, {"propusk_indeks": {"porog_pct": -1, "drugoe": 1}},
    {"propusk_indeks": {"porog_pct": "1"}}, {"propusk_indeks": {"porog_pct": True}}, {"propusk_indeks": {"porog_pct": float("nan")}},
    {"propusk_indeks": {"porog_pct": 20.01}}, {"propusk_indeks": {"rost_pct": -20.01}}, {"propusk_indeks": -1.5},
    {"propusk_indeks": {"porog_pct": 1, "rost_pct": 1}}, {"propusk_indeks": {"porog_pct": 2, "rost_pct": 1}},
    {"propusk_indeks": False}, {"propusk_indeks": [1]},
    {"propusk_pered_pereryvom": True}, {"propusk_pered_pereryvom": False}, {"propusk_pered_pereryvom": 1},
    {"propusk_pered_pereryvom": 5}, {"propusk_pered_pereryvom": 2.5}, {"propusk_pered_pereryvom": "3"},
    {"predel_ubytka_dnya_pct": 0}, {"predel_ubytka_dnya_pct": -1}, {"predel_ubytka_dnya_pct": 20.01},
    {"predel_ubytka_dnya_pct": True}, {"predel_ubytka_dnya_pct": "2"},
    {"vtoroe": {"opisanie": {"storony": "long", "predel_ubytka_dnya_pct": 2}}, "storony": "long"},
    {"vybor": {"kandidaty": [{"propusk_pered_pereryvom": 2}, {"propusk_pered_pereryvom": 3}], "po": "vse", "okno_dnej": 60,
               "shag": "god", "kriterij": "sharp"}},
    {"vybor": {"kandidaty": [{"propusk_indeks": {"porog_pct": 0}}, {"propusk_indeks": {"porog_pct": -1}}], "po": "vse",
               "okno_dnej": 60, "shag": "god", "kriterij": "sharp"}},
    {"vybor": {"kandidaty": [{"predel_ubytka_dnya_pct": 1}, {"predel_ubytka_dnya_pct": 2}], "po": "vse", "okno_dnej": 60,
               "shag": "god", "kriterij": "sharp"}},
])
def test_otkazy(pole):
    with pytest.raises(V.OtkazVarianta):
        V.normalizovat({"strategiya": "S6", **pole})


def test_granicy_dopustimogo():
    for x in (-20, 20, 0):
        assert V.normalizovat({"strategiya": "S5", "propusk_indeks": {"porog_pct": x}})["propusk_indeks"] == {"porog_pct": float(x)}
    assert V.normalizovat({"strategiya": "S5", "predel_ubytka_dnya_pct": 20})["predel_ubytka_dnya_pct"] == 20.0
    assert V.normalizovat({"strategiya": "S5", "propusk_pered_pereryvom": 4.0})["propusk_pered_pereryvom"] == 4


def test_propusk_vo_vtoroe_tolko_vtoroe_pravilo_i_dopusk_nasleduet_ot_bazy():
    vt = {"opisanie": {"storony": "long", "propusk_indeks": {"porog_pct": -1.5}, "propusk_pered_pereryvom": 3}}
    k = V.normalizovat({"strategiya": "S6", "storony": "long", "vtoroe": vt})
    assert "propusk_indeks" not in k and "propusk_pered_pereryvom" not in k
    assert k["vtoroe"]["opisanie"]["propusk_indeks"] == {"porog_pct": -1.5} and k["vtoroe"]["opisanie"]["propusk_pered_pereryvom"] == 3
    assert V.normalizovat(k) == k
    op1 = P._jadro_op(V.normalizovat({"strategiya": "S6", "storony": "long", "propusk_pered_pereryvom": 2, "vtoroe": vt}))
    assert op1["propusk_pered_pereryvom"] == 2 and "vtoroe" not in op1
    assert D._op(V.normalizovat({"strategiya": "S6", "propusk_pered_pereryvom": 4, "dopusk_bumagi": {"okno_dnej": 20, "porog": 0.0}}),
                 top=False)["propusk_pered_pereryvom"] == 4


def test_prichina_predel_dnya_kod_8():
    assert len(E.PRICHINY) == 9 and E.PRICHINY[8] == "predel_dnya" and list(E.PRICHINY[:8]) == [
        "", "vremya", "stop", "cel", "uroven", "maks_barov", "protiv", "period"]


# ---------- пропуск по индексу: граница, NaN, napr_syroj ----------

def bary_s6(izm):
    """Четыре часовых бара 10…13, закрытия 100, 98, 98, 100 при VWAP 100 и ATR 2 — длинное событие S6 на баре 1 (как самопроверка c_signaly)."""
    t = pd.date_range("2021-03-01 10:00", periods=4, freq="h")
    b = pd.DataFrame({"vremya": t, "open": 100.0, "high": 101.0, "low": 99.0, "close": [100.0, 98.0, 98.0, 100.0], "volume": 1.0,
                      "atr": 2.0, "vwap_den": 100.0})
    b["ind_izm"] = np.array([0.0, izm, 0.0, 0.0])
    return b


def napr(izm, propusk):
    return list(S.sobytiya(bary_s6(izm), {"strategiya": "S6", "propusk_indeks": propusk})["napr"])


@pytest.mark.parametrize("izm,propusk,vhodit", [
    (-0.015, {"porog_pct": -1.5}, False), (-0.0149, {"porog_pct": -1.5}, True), (-0.0151, {"porog_pct": -1.5}, False),
    (np.nan, {"porog_pct": -1.5}, False), (0.0, {"porog_pct": 0}, False), (0.001, {"porog_pct": 0}, True),
    (0.015, {"rost_pct": 1.5}, False), (0.0149, {"rost_pct": 1.5}, True), (0.0151, {"rost_pct": 1.5}, False),
    (-0.05, {"rost_pct": 1.5}, True), (np.nan, {"rost_pct": 1.5}, False),
    (0.0, {"porog_pct": -1, "rost_pct": 1}, True), (-0.01, {"porog_pct": -1, "rost_pct": 1}, False),
    (0.01, {"porog_pct": -1, "rost_pct": 1}, False), (0.0099, {"porog_pct": -1, "rost_pct": 1}, True),
    (-0.0099, {"porog_pct": -1, "rost_pct": 1}, True), (np.nan, {"porog_pct": -1, "rost_pct": 1}, False),
])
def test_granica_ind_izm_ravenstvo_i_nan_propusk(izm, propusk, vhodit):
    assert napr(izm, propusk) == ([0, 1, 0, 0] if vhodit else [0, 0, 0, 0])


def test_bez_polya_sobytie_est_i_napr_syroj_ne_menyaetsya():
    bez = S.sobytiya(bary_s6(-0.05), {"strategiya": "S6"})
    s = S.sobytiya(bary_s6(-0.05), {"strategiya": "S6", "propusk_indeks": {"porog_pct": -1.5}})
    assert list(bez["napr"]) == [0, 1, 0, 0] and list(s["napr"]) == [0] * 4
    assert list(s["napr_syroj"]) == list(bez["napr_syroj"]) == [0, 1, 0, 0] and list(s["sila"]) == [0.0] * 4 and list(s["i_urovnya"]) == [-1] * 4


def test_net_stolbca_ind_izm_otkaz():
    b = bary_s6(0.0).drop(columns="ind_izm")
    with pytest.raises(V.OtkazVarianta):
        S.sobytiya(b, {"strategiya": "S6", "propusk_indeks": {"porog_pct": 0}})
    assert list(S.sobytiya(b, {"strategiya": "S6"})["napr"]) == [0, 1, 0, 0]  # поле выключено — столбец не нужен


def test_sochetaetsya_s_filtr_rynok_oba_usloviya():
    b = bary_s6(-0.05)
    b["tr_rynok_200"] = np.int8(-1)
    op = {"strategiya": "S6", "filtr_rynok": "vyshe", "propusk_indeks": {"rost_pct": 1}}
    assert list(S.sobytiya(b, op)["napr"]) == [0] * 4  # индекс разрешает, дневной фильтр — нет
    b["tr_rynok_200"] = np.int8(1)
    assert list(S.sobytiya(b, op)["napr"]) == [0, 1, 0, 0]


# ---------- пропуск и второе правило: действует только поле своего правила ----------

def test_vtoroe_propusk_tolko_u_svoego_pravila():
    c = np.full(9, 100.0)
    c[2], c[5] = 97.0, 97.0  # событие базы (окно 10–13) на 12:00, второго правила (окно 14–17) на 15:00 -> входы на барах 3 и 6
    dfs = {"A": lenta(["2021-03-01"], c, chasy=range(10, 19), vwap_den=100.0, ind_izm=-0.02)}
    pr = {"propusk_indeks": {"porog_pct": -1.5}}
    vt = {"storony": "long", "okno_vhoda": ["14:00", "17:00"]}

    def vhody(baza, vtoroe):
        op = {"strategiya": "S6", "tf": "H1", "storony": "long", "okno_vhoda": ["10:00", "13:00"], **baza,
              "vtoroe": {"opisanie": {**vt, **vtoroe}}}
        r = C4.rynok_iz(dfs)
        r["tf"] = "H1"
        rez = D.poschitat(r, op, s_poziciyami=True)
        return [pd.Timestamp(v).hour for v in rez["sdelki"]["vhod"]]

    assert vhody({}, {}) == [13, 16]
    assert vhody(pr, {}) == [16] and vhody({}, pr) == [13] and vhody(pr, pr) == []


# ---------- пропуск перед перерывом: таблица всех дней ----------

@pytest.mark.parametrize("g", [2, 3, 4])
def test_pered_pereryvom_tablica(g):
    assert list(PR.pered_pereryvom(pd.to_datetime(DNI), g)) == PERED[g]


@pytest.mark.parametrize("g", [2, 3, 4])
@pytest.mark.parametrize("k,pervyj_bar_dnya", [(k, p) for k in range(10) for p in (False, True) if k or p])
def test_vhod_v_den_pered_pereryvom_snyat_inache_est(g, k, pervyj_bar_dnya):
    """Решение на последнем баре прошлого дня (исполнение в день k; у первого дня прошлого нет) либо на первом баре дня k (в тот же день)."""
    resh = 3 * k if pervyj_bar_dnya else 3 * k - 1
    poz = pozicii({"A": lenta(DNI)}, {**OP, "propusk_pered_pereryvom": g}, {"A": {resh: (1, 1.0)}})["A"]
    assert vhod(poz) == (None if PERED[g][k] else resh + 1)
    assert vhod(pozicii({"A": lenta(DNI)}, OP, {"A": {resh: (1, 1.0)}})["A"]) == resh + 1  # контроль: без поля вход есть


def test_pyatnica_g2_g3_propusk_g4_vhod_a_reshenie_v_pyatnicu_na_ponedelnik_vhodit():
    for g, ozhid in ((2, None), (3, None), (4, 9)):  # решение в чт на последнем баре (8), исполнение в пт 10:00 (9)
        assert vhod(pozicii({"A": lenta(DNI)}, {**OP, "propusk_pered_pereryvom": g}, {"A": {8: (1, 1.0)}})["A"]) == ozhid
    for g in (2, 3, 4):  # решение на последнем баре пятницы (11) — исполнение в понедельник (12), понедельник не перед перерывом
        assert vhod(pozicii({"A": lenta(DNI)}, {**OP, "propusk_pered_pereryvom": g}, {"A": {11: (1, 1.0)}})["A"]) == 12


def test_poslednij_den_okna_propusk_pri_lyubom_g_a_pereryv_dlya_ranshe_dnej_ne_zavisit_ot_dlinnogo_okna():
    for g in (2, 3, 4):
        assert PR.pered_pereryvom(pd.to_datetime(DNI[:5]), g)[-1] and PR.pered_pereryvom(pd.to_datetime(DNI[:1]), g)[-1]
        for k in range(2, 11):  # дни раньше последнего дня короткого окна — как в длинном
            assert list(PR.pered_pereryvom(pd.to_datetime(DNI[:k]), g)[:-1]) == PERED[g][:k - 1]


def test_vhod_s_reshenie_v_pyatnicu_ischet_po_dnyu_fakticheskogo_bara_vhoda():
    op = {**OP, "derzhat_dnej": 3, "vhod_s": "12:00"}  # решение 10:00 -> вход 12:00 того же дня; решение 12:00 -> вход в 10:00 следующего дня
    for g in (2, 3, 4):
        poz = pozicii({"A": lenta(DNI)}, {**op, "propusk_pered_pereryvom": g}, {"A": {9: (1, 1.0)}})["A"]  # пт 10:00 -> пт 12:00 (бар 11)
        assert vhod(poz) == (None if g < 4 else 11), g
        poz = pozicii({"A": lenta(DNI)}, {**op, "propusk_pered_pereryvom": g}, {"A": {11: (1, 1.0)}})["A"]  # пт 12:00 -> пн 10:00 (бар 12)
        assert vhod(poz) == 12
    assert vhod(pozicii({"A": lenta(DNI)}, {**op, "propusk_pered_pereryvom": 3}, {"A": {6: (1, 1.0)}})["A"]) == 8  # чт 10:00 -> чт 12:00
    pozdno = {**op, "vhod_s": "13:00"}  # баров с началом ≥ 13:00 в дне нет: вход по первому бару следующего дня бумаги
    for g, ozhid in ((2, None), (3, None), (4, 9)):  # чт 10:00 -> пт 10:00 (бар 9)
        assert vhod(pozicii({"A": lenta(DNI)}, {**pozdno, "propusk_pered_pereryvom": g}, {"A": {6: (1, 1.0)}})["A"]) == ozhid
    for g in (2, 3, 4):  # пт 10:00 -> пн 10:00 (бар 12): день бара входа — понедельник, не пятница
        assert vhod(pozicii({"A": lenta(DNI)}, {**pozdno, "propusk_pered_pereryvom": g}, {"A": {9: (1, 1.0)}})["A"]) == 12


def test_mesto_top_n_svobodno_snyatyj_vhod_ne_zanimaet_mesto():
    dfs = {"A": lenta(DNI), "B": lenta([d for d in DNI if d != "2021-03-05"])}  # у B нет пятницы; решения на последнем баре четверга
    spec = {"A": {8: (1, 2.0)}, "B": {8: (1, 1.0)}}
    op = {**OP, "top_n": 1}
    poz = pozicii(dfs, {**op, "propusk_pered_pereryvom": 3}, spec)  # A исполнялась бы в пятницу (пропуск), B — в понедельник
    assert vhod(poz["A"]) is None and vhod(poz["B"]) == 9
    poz = pozicii(dfs, op, spec)  # контроль без поля: A сильнее и занимает единственное место
    assert vhod(poz["A"]) == 9 and vhod(poz["B"]) is None


def test_raspisanie_obshchij_kalendar_a_ne_dni_bumagi():
    dfs = {"A": lenta(DNI), "B": lenta([d for d in DNI if d != "2021-03-05"])}  # по дням B четверг — перед перерывом 4 дня, по K — нет
    for g in (2, 3, 4):
        poz = pozicii(dfs, {**OP, "propusk_pered_pereryvom": g}, {"B": {5: (1, 1.0)}})["B"]  # решение на последнем баре вторника, вход чт 10:00
        assert vhod(poz) == 6


def test_invariant_poz_ne_rastet_v_dni_pered_pereryvom_a_kontrol_narushaet():
    rng = np.random.default_rng(7)
    dfs = {tk: lenta(DNI) for tk in "ABC"}
    spec = {tk: {i: (int(rng.choice([-1, 1])), float(rng.uniform(0.1, 2))) for i in range(30) if rng.random() < 0.4} for tk in "ABC"}
    den = np.repeat(np.arange(10), 3)
    for g in (2, 3, 4):
        poz = pozicii(dfs, {**OP, "propusk_pered_pereryvom": g}, spec)
        for tk in "ABC":
            a = np.abs(poz[tk])
            for t in range(1, 30):
                if PERED[g][den[t]]:
                    assert a[t] <= a[t - 1], (g, tk, t)
    poz = pozicii(dfs, OP, spec)  # контроль: без поля на тех же событиях на днях с пропуском входы бывают
    assert any(abs(poz[tk][t]) > abs(poz[tk][t - 1]) for tk in "ABC" for t in range(1, 30) if PERED[2][den[t]])


# ---------- не из будущих цен ----------

def test_porcha_cen_i_obemov_posle_T_ne_menyaet_poziciyu_do_T():
    rng = np.random.default_rng(11)
    n = 30
    op = {**OP, "tf": "H1", "derzhat_dnej": 2, "propusk_indeks": {"porog_pct": -1.0}, "propusk_pered_pereryvom": 3,
          "okno_vhoda": ["10:00", "17:00"]}

    def frames(T=None):
        dfs = {}
        for tk in "ABC":
            c = rng.uniform(94, 106, n)
            dfs[tk] = lenta(DNI, c, vwap_den=100.0, ind_izm=rng.uniform(-0.03, 0.03, n))
        return dfs

    def polzovat(dfs):
        r = C4.rynok_iz(dfs)
        r["tf"] = "H1"
        rez = D.poschitat(r, op, s_poziciyami=True)
        return {tk: g["poz"].to_numpy() for tk, g in rez["pozicii"].groupby("ticker")}

    dfs = frames()
    ish = polzovat(dfs)
    assert sum(int((p != 0).sum()) for p in ish.values()) > 0  # проверка не пустая
    for iT in (6, 13, 20):
        isporchennye = {}
        for tk, d in dfs.items():
            d = d.copy()
            posle = np.arange(n) >= iT
            for kol in ("open", "close", "high", "low", "volume", "obem_sr", "atr", "vwap_den"):
                d.loc[posle, kol] = rng.uniform(50, 150, posle.sum())
            d.loc[posle, "ind_izm"] = rng.uniform(-0.2, 0.2, posle.sum())
            isporchennye[tk] = d
        novye = polzovat(isporchennye)
        for tk in "ABC":
            np.testing.assert_array_equal(novye[tk][:iT + 1], ish[tk][:iT + 1])


def test_udalenie_bumagi_v_den_d_plyus_1_ne_menyaet_pered_dnya_d():
    polnye = {"A": lenta(DNI), "B": lenta(DNI)}
    for k in range(9):
        bez = {"A": polnye["A"], "B": lenta([d for i, d in enumerate(DNI) if i != k + 1])}  # у B нет дня k+1, у A — есть
        K = C4.rynok_iz(bez)["dni"]
        assert list(K) == list(pd.to_datetime(DNI))
        for g in (2, 3, 4):
            assert PR.pered_pereryvom(K, g)[k] == PERED[g][k]
