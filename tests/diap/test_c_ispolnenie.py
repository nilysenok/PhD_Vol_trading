"""Ц2а, Т2.1–Т2.4, Т2.7, Т2.9: ядро позиций и исполнение (контракт C_KONTRAKT.md, раздел 3; стыки 19 и Ц2а-Ц2б).

`rynok` строится руками по формату раздела 2.1 (из Ц1 ничего не импортируется). События задаются вручную.
Мутации: комиссия одна вместо двух; poz[t] = plan[t]; комиссия в день решения и без множителя размера;
выход по закрытию (не по открытию) следующего бара; выход на последнем баре, а не в vremya_vyhoda;
порядок причин; отбор по sila следующего бара.
"""
import inspect
import os
import sys
from math import log
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

KOREN = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("C_SKRIPTY", str(KOREN / "scripts/diap")))
import c_ispolnenie as E  # noqa: E402
import c_signaly as S  # noqa: E402

KOM = 0.0005
NAN = np.nan


@pytest.fixture(autouse=True)
def _svoj_modul(monkeypatch):
    """numba при загрузке кэша ищет модуль ядра в sys.modules по имени: чужой тест мог оставить там подмену."""
    monkeypatch.setitem(sys.modules, "c_ispolnenie", E)


def chasy(den, c0, c1):
    return [f"{den} {h:02d}:00" for h in range(c0, c1 + 1)]


def kadry(vr, o, c, atr=2.0, **extra):
    vr = pd.DatetimeIndex(pd.to_datetime(vr))
    o, c = np.asarray(o, float), np.asarray(c, float)
    d = pd.DataFrame({"vremya": vr, "den": vr.normalize(), "open": o, "close": c})
    d["high"], d["low"] = np.maximum(o, c) + 0.5, np.minimum(o, c) - 0.5
    d["volume"], d["atr"], d["obem_sr"] = 1000.0, atr, 1000.0
    for imya in ("S2", "S1", "P", "R1", "R2", "vwap_den", "vwap_ned", "vwap_mes"):
        d[imya] = NAN
    for imya in ("tr_bum_50", "tr_bum_100", "tr_bum_200", "tr_rynok_50", "tr_rynok_100", "tr_rynok_200"):
        d[imya] = np.int8(1)
    for k, v in extra.items():
        d[k] = v
    return d


def rynok_iz(dfs):
    setka = pd.DatetimeIndex(sorted(set().union(*[set(d["vremya"]) for d in dfs.values()])))
    dni = pd.DatetimeIndex(sorted(set().union(*[set(d["den"]) for d in dfs.values()])))
    bary = {}
    for tk, d in dfs.items():
        d = d.copy()
        d["i_setki"], d["i_dnya"] = setka.get_indexer(d["vremya"]), dni.get_indexer(d["den"])
        bary[tk] = d
    return {"v": 1, "tf": "H1", "bumagi": sorted(dfs), "bary": bary, "setka": setka, "dni": dni}


def ev(n, spec=None, syr=None):
    """spec: {индекс бара: (napr, sila[, i_urovnya])}; syr: {индекс: napr_syroj} сверх события входа."""
    napr, sila, iur = np.zeros(n, np.int8), np.zeros(n), np.full(n, -1, np.int8)
    for i, v in (spec or {}).items():
        napr[i], sila[i] = v[0], v[1]
        if len(v) > 2:
            iur[i] = v[2]
    sy = napr.copy()
    for i, s in (syr or {}).items():
        sy[i] = s
    return {"napr": napr, "sila": sila, "i_urovnya": iur, "napr_syroj": sy}


def op6(**kw):
    return {"strategiya": "S6", "perenos": True, "vyhod_uroven": False, **kw}


def schet(dfs, op, spec, **kw):
    r = rynok_iz(dfs)
    syr = kw.pop("syr", None) or {}
    sob = {tk: ev(len(dfs[tk]), spec.get(tk), syr.get(tk)) for tk in dfs}
    poz, sd = E.pozicii(r, op, sob, **kw)
    return r, poz, sd


def odin(o, c, spec, op, den="2021-03-01", **extra):
    vr = chasy(den, 10, 10 + len(o) - 1)
    r, poz, sd = schet({"A": kadry(vr, o, c, **extra)}, op, {"A": spec})
    return r["bary"]["A"], poz["A"], sd


# ---------- Т2.1 ручной пример ----------

def test_t21_ruchnoj_primer_dve_komissii_razryv_telo():
    o, c = [100, 101, 103, 105, 107], [100, 102, 104, 106, 108]
    b, poz, sd = odin(o, c, {0: (1, 1.0)}, op6(maks_barov=2))
    assert list(poz) == [0, 1, 1, 0, 0]
    d = E.v_dni(b, poz)
    assert len(d) == 1
    ozhid = log(102 / 101) + (log(103 / 102) + log(104 / 103)) + log(105 / 104) - 2 * KOM
    assert d["net"].iloc[0] == pytest.approx(ozhid, abs=1e-12) == pytest.approx(log(105 / 101) - 0.001, abs=1e-12)
    assert d["komissiya"].iloc[0] == pytest.approx(0.001) and d["oborot"].iloc[0] == 2 and d["vhody"].iloc[0] == 1
    assert d["eksp"].iloc[0] == pytest.approx(2 / 5)
    assert list(d.columns) == ["den", "net", "eksp", "vhody", "oborot", "komissiya"]
    s = sd.iloc[0]
    assert len(sd) == 1 and s["storona"] == "long" and s["ves"] == 1 and s["barov"] == 2 and s["prichina"] == "maks_barov"
    assert s["vhod"] == pd.Timestamp("2021-03-01 11:00") and s["vyhod"] == pd.Timestamp("2021-03-01 13:00")
    assert (s["cena_vhoda"], s["cena_vyhoda"]) == (101, 105)
    assert s["rezultat"] == pytest.approx(d["net"].iloc[0], abs=1e-12)
    assert list(sd.columns) == ["ticker", "vhod", "vyhod", "storona", "ves", "cena_vhoda", "cena_vyhoda", "barov",
                                "rezultat", "prichina"]


def test_v_dni_bez_pozicii_i_pustaya_lenta():
    b = kadry(chasy("2021-03-01", 10, 12), [100, 101, 102], [101, 102, 103])
    d = E.v_dni(b, np.zeros(3))
    assert d["net"].iloc[0] == 0 and d["eksp"].iloc[0] == 0 and d["vhody"].iloc[0] == 0 and d["oborot"].iloc[0] == 0
    assert len(E.v_dni(b.iloc[:0], np.zeros(0))) == 0
    _, poz, sd = odin([100, 101, 102], [101, 102, 103], {}, op6())
    assert not poz.any() and len(sd) == 0 and E.chislo_vynuzhdennyh(sd) == 0


def test_korotkaya_poziciya_znak():
    b, poz, sd = odin([100, 100, 98, 97, 97], [100, 99, 97, 97, 97], {0: (-1, 1.0)}, op6(maks_barov=2))
    assert list(poz) == [0, -1, -1, 0, 0]
    d = E.v_dni(b, poz)
    assert d["net"].iloc[0] == pytest.approx(-log(97 / 100) - 0.001, abs=1e-12)
    assert sd.iloc[0]["storona"] == "short" and sd.iloc[0]["rezultat"] == pytest.approx(d["net"].iloc[0], abs=1e-12)


# ---------- Т2.2 исполнение на баре сигнала ----------

def test_t22_skachok_na_bare_signala_ne_v_sdelke():
    o = [100, 100, 120, 121, 121]
    c = [100, 120, 121, 121, 121]      # бар 1 — бар сигнала, скачок внутри него
    b, poz, sd = odin(o, c, {1: (1, 1.0)}, op6(maks_barov=1))
    assert poz[1] == 0 and list(poz) == [0, 0, 1, 0, 0]
    d = E.v_dni(b, poz)
    assert d["net"].iloc[0] == pytest.approx(log(121 / 120) - 2 * KOM, abs=1e-12)
    assert sd.iloc[0]["cena_vhoda"] == 120


# ---------- Т2.3 комиссия на границах ----------

def test_t23_vyhod_po_otkrytiyu_sleduyushchego_dnya_razmer_17_na_2():
    r1 = chasy("2021-03-01", 10, 17)   # день заканчивается баром 17:00: бара после vremya_vyhoda нет
    r2 = chasy("2021-03-02", 10, 12)
    o = [100] * 8 + [90] * 3
    c = [100] * 8 + [90] * 3
    op = {"strategiya": "S6", "vyhod_uroven": False, "top_n": 2, "ves": "1/N"}
    r, poz, sd = schet({"A": kadry(r1 + r2, o, c)}, op, {"A": {0: (1, 1.0)}})
    assert poz["A"][1] == pytest.approx(8.5) and poz["A"][7] == pytest.approx(8.5) and poz["A"][8] == 0
    d = E.v_dni(r["bary"]["A"], poz["A"])
    k = KOM * 8.5
    assert list(d["komissiya"]) == [pytest.approx(k), pytest.approx(k)]      # вход — в день 1, выход — в день исполнения
    assert d["net"].iloc[0] == pytest.approx(-k, abs=1e-12)
    assert d["net"].iloc[1] == pytest.approx(8.5 * log(90 / 100) - k, abs=1e-12)
    assert d["eksp"].iloc[1] == pytest.approx(8.5) and list(d["vhody"]) == [1, 0]
    assert len(sd) == 1 and sd.iloc[0]["ves"] == pytest.approx(8.5) and sd.iloc[0]["prichina"] == "vremya"
    assert sd.iloc[0]["rezultat"] == pytest.approx(d["net"].sum(), abs=1e-12)
    assert E.chislo_vynuzhdennyh(sd) == 1


def test_t23_vhod_na_pervom_bare_dnya_komissiya_v_den_ispolneniya():
    vr = chasy("2021-03-01", 10, 12) + chasy("2021-03-02", 10, 12)
    o = [100, 100, 100, 102, 104, 104]
    c = [100, 100, 100, 103, 104, 104]
    r, poz, sd = schet({"A": kadry(vr, o, c)}, {"strategiya": "S6", "perenos": True, "vyhod_uroven": False, "maks_barov": 1,
                                                  "top_n": 2, "ves": "1/N"}, {"A": {2: (1, 1.0)}})  # решение на последнем баре дня 1
    assert list(poz["A"]) == [0, 0, 0, 8.5, 0, 0]
    d = E.v_dni(r["bary"]["A"], poz["A"])
    assert d["komissiya"].iloc[0] == 0 and d["net"].iloc[0] == 0 and d["vhody"].iloc[0] == 0
    assert d["komissiya"].iloc[1] == pytest.approx(2 * KOM * 8.5)
    assert d["net"].iloc[1] == pytest.approx(8.5 * log(104 / 102) - 2 * KOM * 8.5, abs=1e-12)
    assert list(d["vhody"]) == [0, 1]
    assert sd.iloc[0]["rezultat"] == pytest.approx(d["net"].sum(), abs=1e-12)


def test_tozhdestvo_rezultat_i_net_na_sluchajnyh_lentah():
    rng = np.random.default_rng(11)
    dfs, spec = {}, {}
    vr = sum([chasy(f"2021-03-0{d}", 10, 18) for d in range(1, 6)], [])
    for tk in "ABCDE":
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(vr))))
        o = np.concatenate([[c[0]], c[:-1]]) * np.exp(rng.normal(0, 0.003, len(vr)))
        dfs[tk] = kadry(vr, o, c)
        spec[tk] = {int(i): (int(rng.choice([-1, 1])), float(rng.uniform(0.1, 3))) for i in rng.choice(len(vr), 12)}
    for kw in ({}, {"perenos": True, "maks_barov": 4}, {"stop_atr": 0.3, "cel_atr": 0.5, "perenos": True},
               {"top_n": 2, "ves": "1/N", "maks_barov": 3}):
        r, poz, sd = schet(dfs, {"strategiya": "S6", "vyhod_uroven": False, **kw}, spec)
        assert len(sd) > 0
        for tk in dfs:
            net = E.v_dni(r["bary"][tk], poz[tk])["net"].sum()
            assert sd.loc[sd["ticker"] == tk, "rezultat"].sum() == pytest.approx(net, abs=1e-9)


def test_otkrytaya_v_konce_ryada_sdelka():
    b, poz, sd = odin([100, 101, 102, 103], [100, 101, 102, 103], {2: (1, 1.0)}, op6())
    assert list(poz) == [0, 0, 0, 1]
    s = sd.iloc[0]
    assert s["prichina"] == "otkryta" and pd.isna(s["vyhod"]) and pd.isna(s["cena_vyhoda"]) and s["barov"] == 1
    assert s["rezultat"] == pytest.approx(E.v_dni(b, poz)["net"].sum(), abs=1e-12)
    # решение о выходе на последнем баре ряда исполнить нечем — позиция остаётся открытой
    _, poz2, sd2 = odin([100, 101, 102], [100, 101, 102], {0: (1, 1.0)}, op6(maks_barov=2))
    assert list(poz2) == [0, 1, 1] and sd2.iloc[0]["prichina"] == "otkryta"


# ---------- Т2.4 без переноса / с переносом ----------

def test_t24_bez_perenosa_poz_nul_s_vremeni_vyhoda():
    vr = chasy("2021-03-01", 10, 18) + chasy("2021-03-02", 10, 12)
    n = len(vr)
    b = kadry(vr, [100] * n, [100] * n)
    r = rynok_iz({"A": b})
    op = {"strategiya": "S6", "vyhod_uroven": False}
    p, sd = E.pozicii(r, op, {"A": ev(n, {0: (1, 1.0)})})
    assert list(p["A"][:9]) == [0, 1, 1, 1, 1, 1, 1, 1, 0]       # бар 18:00 — позиции нет
    d = E.v_dni(b, p["A"])
    assert d["eksp"].iloc[1] == 0 and d["eksp"].iloc[0] == pytest.approx(7 / 9)  # перенос не попал в следующий день
    assert sd.iloc[0]["prichina"] == "vremya" and E.chislo_vynuzhdennyh(sd) == 0
    # входов на барах с началом + длина >= vremya_vyhoda нет
    for i in (7, 8):
        p2, sd2 = E.pozicii(r, op, {"A": ev(n, {i: (1, 1.0)})})
        assert not p2["A"].any() and len(sd2) == 0
    p3, _ = E.pozicii(r, op, {"A": ev(n, {6: (1, 1.0)})})
    assert p3["A"][7] == 1 and p3["A"][8] == 0


def test_t24_vremya_vyhoda_zadano_i_net_bara_posle():
    vr = chasy("2021-03-01", 10, 17)
    b = kadry(vr, [100] * 8, [100] * 8)
    p, sd = E.pozicii(rynok_iz({"A": b}), {"strategiya": "S6", "vyhod_uroven": False, "vremya_vyhoda": "15:00"},
                      {"A": ev(8, {0: (1, 1.0)})})
    assert list(p["A"]) == [0, 1, 1, 1, 1, 0, 0, 0]       # решение на 14:00 (14:00 + час = 15:00), исполнение в 15:00
    # короткий день: последний бар 16:00 раньше vremya_vyhoda — бара после времени выхода нет -> выход по открытию следующего дня
    vr2 = chasy("2021-03-01", 10, 16) + chasy("2021-03-02", 10, 11)
    o = [100] * 7 + [95, 95]
    r, poz, sd2 = schet({"A": kadry(vr2, o, o)}, {"strategiya": "S6", "vyhod_uroven": False}, {"A": {0: (1, 1.0)}})
    assert list(poz["A"]) == [0, 1, 1, 1, 1, 1, 1, 0, 0] and sd2.iloc[0]["prichina"] == "vremya"
    assert E.chislo_vynuzhdennyh(sd2) == 1
    d = E.v_dni(r["bary"]["A"], poz["A"])
    assert d["net"].iloc[1] == pytest.approx(log(95 / 100) - KOM, abs=1e-12) and d["eksp"].iloc[1] == 1
    # вход на последнем баре короткого дня запрещён
    _, poz3, _ = schet({"A": kadry(vr2, o, o)}, {"strategiya": "S6", "vyhod_uroven": False}, {"A": {6: (1, 1.0)}})
    assert not poz3["A"].any()


def test_t24_s_perenosom_nochnoj_razryv_v_net_sleduyushchego_dnya():
    vr = chasy("2021-03-01", 10, 12) + chasy("2021-03-02", 10, 12)
    o = [100, 100, 100, 95, 97, 97]
    c = [100, 100, 100, 96, 97, 97]
    r, poz, sd = schet({"A": kadry(vr, o, c)}, op6(maks_barov=3), {"A": {0: (1, 1.0)}})
    assert list(poz["A"]) == [0, 1, 1, 1, 0, 0]
    d = E.v_dni(r["bary"]["A"], poz["A"])
    assert d["net"].iloc[0] == pytest.approx(-KOM, abs=1e-12)
    assert d["net"].iloc[1] == pytest.approx(log(97 / 100) - KOM, abs=1e-12)    # ночь: 100 -> 95 достаётся позиции
    assert d["eksp"].iloc[1] == pytest.approx(1.0)                              # день занят перенесённой позицией
    assert E.chislo_vynuzhdennyh(sd) == 0 and sd.iloc[0]["prichina"] == "maks_barov"


# ---------- Т2.7 выходы ----------

def test_t27_stop_dlinnoj_razryv_cherez_stop_v_ubytok():
    o, c = [100, 100, 99, 90, 90], [100, 99, 97, 90, 90]
    b, poz, sd = odin(o, c, {0: (1, 1.0)}, op6(stop_atr=1))     # стоп 100 - 1*2 = 98; закрытие 97 -> решение
    assert list(poz) == [0, 1, 1, 0, 0]
    s = sd.iloc[0]
    assert s["prichina"] == "stop" and s["cena_vyhoda"] == 90 and s["cena_vhoda"] == 100
    assert s["rezultat"] == pytest.approx(log(90 / 100) - 2 * KOM, abs=1e-12) and s["rezultat"] < log(98 / 100)


def test_t27_stop_korotkoj_i_cel():
    b, poz, sd = odin([100, 100, 101, 110, 110], [100, 101, 103, 110, 110], {0: (-1, 1.0)}, op6(stop_atr=1))
    s = sd.iloc[0]
    assert list(poz) == [0, -1, -1, 0, 0] and s["prichina"] == "stop" and s["cena_vyhoda"] == 110
    assert s["rezultat"] == pytest.approx(-log(110 / 100) - 2 * KOM, abs=1e-12)
    _, poz2, sd2 = odin([100, 100, 101, 103.5, 104], [100, 101, 103, 103.5, 104], {0: (1, 1.0)}, op6(cel_atr=1))
    assert sd2.iloc[0]["prichina"] == "cel" and sd2.iloc[0]["cena_vyhoda"] == 103.5
    _, poz3, sd3 = odin([100, 100, 99, 96.5, 96], [100, 99, 97, 96.5, 96], {0: (-1, 1.0)}, op6(cel_atr=1))
    assert sd3.iloc[0]["prichina"] == "cel" and sd3.iloc[0]["cena_vyhoda"] == 96.5


def _prichina(c, opkw, spec=None, syr=None, granicy=None, **extra):
    n = len(c)
    o = [c[0]] + list(c[:-1])
    vr = chasy("2021-03-01", 10, 10 + n - 1)
    r = rynok_iz({"A": kadry(vr, o, c, **extra)})
    gr = None if granicy is None else {"A": np.isin(np.arange(n), granicy)}
    p, sd = E.pozicii(r, op6(**opkw), {"A": ev(n, spec or {0: (1, 1.0)}, syr)}, granicy=gr)
    return list(p["A"]), sd.iloc[0]["prichina"], sd.iloc[0]["barov"]


def test_t27_poryadok_prichin_na_odnom_bare():
    c1 = [100, 100, 97, 97]                 # вход по 100; на баре 1 закрытие 100 -> нет; бар 2: 97 (стоп 98)
    assert _prichina(c1, {"stop_atr": 1, "maks_barov": 2})[1] == "stop"          # стоп раньше maks_barov
    c2 = [100, 100, 103, 103]
    assert _prichina(c2, {"cel_atr": 1, "maks_barov": 2})[1] == "cel"            # цель раньше maks_barov
    assert _prichina(c2, {"cel_atr": 1, "vyhod_uroven": True}, vwap_den=102.5)[1] == "cel"   # цель раньше уровня
    assert _prichina(c2, {"maks_barov": 2, "vyhod_uroven": True}, vwap_den=102.5)[1] == "uroven"  # уровень раньше maks_barov
    assert _prichina(c1, {"maks_barov": 2}, syr={2: -1})[1] == "maks_barov"      # maks_barov раньше protiv
    assert _prichina(c1, {}, syr={2: -1}, granicy=[2])[1] == "protiv"            # protiv раньше period
    assert _prichina(c1, {}, granicy=[2])[1] == "period"
    assert _prichina(c1, {"stop_atr": 1}, granicy=[2], syr={2: -1})[1] == "stop"


def test_t27_vremya_pervee_stopa_i_reshenie_po_zakrytiyu():
    vr = chasy("2021-03-01", 10, 18)
    c = [100, 100, 100, 100, 100, 100, 100, 97, 97]
    b = kadry(vr, [100] * 9, c)
    p, sd = E.pozicii(rynok_iz({"A": b}), {"strategiya": "S6", "vyhod_uroven": False, "stop_atr": 1}, {"A": ev(9, {0: (1, 1.0)})})
    assert sd.iloc[0]["prichina"] == "vremya" and list(p["A"][-3:]) == [1, 1, 0]


def test_t27_protiv_ne_perevorachivaet_i_ne_zavisit_ot_fil_trov():
    # встречное событие закрывает; отфильтрованное окном входа — тоже; разворота нет
    vr = chasy("2021-03-01", 10, 16)
    c = [100, 98, 99, 102, 99, 97, 100]
    d = kadry(vr, [c[0]] + c[:-1], c, vwap_den=100.0)
    op = {"strategiya": "S6", "perenos": True, "vyhod_uroven": False, "okno_vhoda": ["10:00", "11:30"]}
    r = rynok_iz({"A": d})
    sob = {"A": S.sobytiya(d, op)}
    assert list(sob["A"]["napr"]) == [0, 1, 0, 0, 0, 0, 0] and sob["A"]["napr_syroj"][3] == -1
    p, sd = E.pozicii(r, op, sob)
    assert list(p["A"]) == [0, 0, 1, 1, 0, 0, 0]          # вход на баре 1, выход «protiv» по решению на баре 3
    assert sd.iloc[0]["prichina"] == "protiv" and len(sd) == 1


def test_t27_uroven_s5_otskok_sosed_po_imeni():
    L = dict(S2=90.0, S1=95.0, P=100.0, R1=105.0, R2=110.0)
    op = {"strategiya": "S5", "perenos": True}
    def prich(c, iur, napr, opkw=None):
        n = len(c)
        vr = chasy("2021-03-01", 10, 10 + n - 1)
        r = rynok_iz({"A": kadry(vr, [c[0]] + c[:-1], c, **L)})
        p, sd = E.pozicii(r, {**op, **(opkw or {})}, {"A": ev(n, {0: (napr, 1.0, iur)})})
        return None if len(sd) == 0 else (sd.iloc[0]["prichina"], int(sd.iloc[0]["barov"]))
    assert prich([96, 96, 98, 100, 101, 101], 1, 1) == ("uroven", 3)         # длинная от S1 -> P: close >= 100
    assert prich([104, 104, 102, 100, 99, 99], 3, -1) == ("uroven", 3)       # короткая от R1 -> P: close <= 100
    assert prich([109, 109, 112, 118, 120, 120], 4, 1, {"maks_barov": 3})[0] == "maks_barov"   # у R2 соседа нет
    assert prich([91, 91, 85, 80, 78, 78], 0, -1, {"maks_barov": 3})[0] == "maks_barov"       # у S2 соседа нет
    assert prich([96, 96, 99.9, 99.9, 99.9, 99.9], 1, 1, {"maks_barov": 9})[0] == "otkryta"   # 99.9 < 100
    # пробой: возврат за пробитый уровень сегодняшнего дня
    assert prich([101, 101, 102, 99.5, 99.5, 99.5], 2, 1, {"rezhim": "proboj"}) == ("uroven", 3)
    assert prich([99, 99, 98, 100.5, 100.5, 100.5], 2, -1, {"rezhim": "proboj"}) == ("uroven", 3)


def test_t27_uroven_s6_vwap_otskok_i_proboj_i_nan():
    def prich(c, napr, rezhim, W=100.0):
        n = len(c)
        vr = chasy("2021-03-01", 10, 10 + n - 1)
        r = rynok_iz({"A": kadry(vr, [c[0]] + c[:-1], c, vwap_den=W)})
        p, sd = E.pozicii(r, {"strategiya": "S6", "perenos": True, "rezhim": rezhim}, {"A": ev(n, {0: (napr, 1.0)})})
        return sd.iloc[0]["prichina"]
    assert prich([97, 97, 99, 100, 100], 1, "otskok") == "uroven"      # close >= W
    assert prich([103, 103, 101, 100, 100], -1, "otskok") == "uroven"  # close <= W
    assert prich([103, 103, 101, 99.9, 99.9], 1, "proboj") == "uroven"  # close < W
    assert prich([97, 97, 99, 100.1, 100.1], -1, "proboj") == "uroven"  # close > W
    assert prich([97, 97, 99, 100, 100], 1, "otskok", W=np.nan) == "otkryta"


# ---------- Т2.8 фильтры не закрывают позицию (на уровне исполнения) ----------

def test_t28_pustoe_sobytie_ne_zakryvaet_poziciyu():
    b, poz, sd = odin([100] * 5, [100] * 5, {0: (1, 1.0)}, op6())   # событий больше нет (napr = 0, napr_syroj = 0)
    assert list(poz) == [0, 1, 1, 1, 1] and sd.iloc[0]["prichina"] == "otkryta"


# ---------- Т2.9 top_n ----------

def _tri(spec, top_n=2, n=5, **opkw):
    vr = chasy("2021-03-01", 10, 10 + n - 1)
    dfs = {tk: kadry(vr, [100] * n, [100] * n) for tk in "ABC"}
    op = {"strategiya": "S6", "perenos": True, "vyhod_uroven": False, "top_n": top_n, "ves": "1/N", **opkw}
    return schet(dfs, op, spec)


def test_t29_dva_silnejshih_iz_treh_i_zanyatoe_mesto_ne_otdayotsya():
    r, poz, sd = _tri({"A": {0: (1, 1.0), 1: (1, 10.0)}, "B": {0: (1, 3.0)}, "C": {0: (1, 2.0)}})
    assert list(poz["B"]) == [0] + [8.5] * 4 and list(poz["C"]) == [0] + [8.5] * 4
    assert not poz["A"].any()                               # сильное событие A на баре 1 место не забирает
    assert sorted(sd["ticker"]) == ["B", "C"]
    summa = sum(np.abs(poz[t]) for t in "ABC") / 17
    assert summa.max() <= 1 + 1e-12 and summa.max() == pytest.approx(1.0)


def test_t29_ravenstvo_po_alfavitu():
    _, poz, _ = _tri({"C": {0: (1, 1.0)}, "A": {0: (1, 1.0)}, "B": {0: (1, 1.0)}})
    assert poz["A"][1] == 8.5 and poz["B"][1] == 8.5 and poz["C"][1] == 0


def test_t29_bez_top_n_vse_vhodyat_a_ves_1_17():
    vr = chasy("2021-03-01", 10, 14)
    dfs = {tk: kadry(vr, [100] * 5, [100] * 5) for tk in "ABC"}
    _, poz, _ = schet(dfs, op6(), {tk: {0: (1, 1.0)} for tk in "ABC"})
    assert all(poz[t][1] == 1.0 for t in "ABC")
    _, poz2, _ = schet(dfs, op6(top_n=1), {tk: {0: (1, 1.0)} for tk in "ABC"})
    assert poz2["A"][1] == 1.0 and poz2["B"][1] == 0   # ves "1/17" при top_n — размер 1


def test_t29_vyhod_osvobozhdaet_mesto_tolko_esli_ispolnitsya_ne_pozzhe_vhoda():
    """Пропуски баров: «лишнего» места на миг быть не должно (Σ|poz|/17 <= 1 на каждом моменте сетки)."""
    t = chasy("2021-03-01", 10, 14)
    a_idx = [0, 1, 3, 4]                            # у A нет бара 12:00
    dfa = kadry([t[i] for i in a_idx], [100] * 4, [100] * 4)
    dfb = kadry(t, [100] * 5, [100] * 5)
    op = op6(top_n=1, ves="1/N", maks_barov=1)
    r = rynok_iz({"A": dfa, "B": dfb})
    sob = {"A": ev(4, {0: (1, 5.0)}), "B": ev(5, {1: (1, 9.0), 2: (1, 9.0)})}
    p, sd = E.pozicii(r, op, sob)                    # без ошибки ядра
    assert list(p["A"]) == [0, 17, 0, 0]            # вход t1, выход решён на t1, исполнен на t3 (следующий бар A)
    assert list(p["B"]) == [0, 0, 0, 17, 0]         # вход по событию на t1 заблокирован (A ушёл бы позже), вход по t2 — на t3
    A_poz = np.array([0, 17, 17, 0, 0.0])           # A держит позицию на баре 12:00 (бара нет)
    assert (A_poz + np.abs(p["B"])).max() / 17 <= 1 + 1e-12


def test_plecho_oshibka_yadra(monkeypatch):
    vr = chasy("2021-03-01", 10, 12)
    dfs = {tk: kadry(vr, [100] * 3, [100] * 3) for tk in "AB"}
    monkeypatch.setattr(E, "N_BUMAG", 1)
    with pytest.raises(E.OshibkaYadra):
        schet(dfs, op6(), {"A": {0: (1, 1.0)}, "B": {0: (1, 1.0)}})


# ---------- безопасность к будущему и стык ----------

def test_poz_ne_zavisit_ot_budushchih_cen():
    rng = np.random.default_rng(5)
    vr = sum([chasy(f"2021-03-0{d}", 10, 18) for d in range(1, 5)], [])
    n = len(vr)
    dfs, spec = {}, {}
    for tk in "ABC":
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        dfs[tk] = kadry(vr, np.concatenate([[c[0]], c[:-1]]), c)
        spec[tk] = {int(i): (int(rng.choice([-1, 1])), float(rng.uniform(0.1, 3))) for i in rng.choice(n, 10)}
    op = {"strategiya": "S6", "vyhod_uroven": False, "perenos": True, "stop_atr": 0.4, "cel_atr": 0.6, "top_n": 2, "ves": "1/N"}
    _, p0, _ = schet(dfs, op, spec)
    T = 17
    dfs2 = {tk: d.copy() for tk, d in dfs.items()}
    for d in dfs2.values():
        d.loc[T:, "open"] = 50.0
        d.loc[T:, "close"] = 200.0
    _, p1, _ = schet(dfs2, op, spec)
    for tk in dfs:
        assert np.array_equal(p0[tk][: T + 1], p1[tk][: T + 1])


def test_stik_c2b_signatury():
    assert list(inspect.signature(E.pozicii).parameters) == ["rynok", "op", "sobytiya_po_bumagam", "zapret", "granicy"]
    assert E.pozicii.__defaults__ == (None, None)
    assert list(inspect.signature(E.v_dni).parameters) == ["bary", "poz", "komissiya"]
    assert inspect.signature(E.v_dni).parameters["komissiya"].default == 0.0005
    assert list(inspect.signature(S.sobytiya).parameters) == ["bary", "op"]


def test_zapret_i_granicy():
    vr = chasy("2021-03-01", 10, 14)
    dfs = {"A": kadry(vr, [100] * 5, [100] * 5)}
    r = rynok_iz(dfs)
    sob = {"A": ev(5, {0: (1, 1.0), 2: (1, 1.0)})}
    p, _ = E.pozicii(r, op6(), sob, zapret={"A": np.array([True, False, False, False, False])})
    assert not p["A"][:3].any() and p["A"][3] == 1       # запрещён вход по событию бара 0, вход по бару 2 — исполнен на баре 3
    p2, sd2 = E.pozicii(r, op6(), {"A": ev(5, {0: (1, 1.0)})}, granicy={"A": np.array([0, 0, 1, 0, 0], bool)})
    assert list(p2["A"]) == [0, 1, 1, 0, 0] and sd2.iloc[0]["prichina"] == "period"


# ---------- Ц5б: пробелы тестов ядра (замечания ревизора К2: M4, M17) ----------

def _dva_dnya_atr(o, c, atr, op, storona=1):
    """Два дня по три бара, ATR по барам; решение на баре 0 → вход по открытию бара 1."""
    vr = chasy("2021-03-01", 10, 12) + chasy("2021-03-02", 10, 12)
    _, poz, sd = schet({"A": kadry(vr, o, c, atr=atr)}, op, {"A": {0: (storona, 1.0)}})
    return list(poz["A"]), sd.iloc[0]["prichina"]


@pytest.mark.parametrize("pole", ["stop_atr", "cel_atr"])
@pytest.mark.parametrize("storona", [1, -1])
@pytest.mark.parametrize("atr_dnya_2", [10.0, 0.5])
def test_stop_i_cel_po_atr_dnya_vhoda_a_ne_tekushchego_dnya(pole, storona, atr_dnya_2):
    """Вход по 100 при ATR дня входа 2: уровень выхода на расстоянии 2 (98/102). ATR второго дня (10 или 0,5) его не меняет:
    закрытие первого бара второго дня на расстоянии 2,5 — выход при любом ATR; на 1,5 — выхода нет при любом ATR."""
    atr, vniz = [2.0] * 3 + [atr_dnya_2] * 3, (pole == "stop_atr") == (storona > 0)
    for rasst, ozhid_poz, ozhid_pr in ((2.5, [0, storona, storona, storona, 0, 0], pole[:-4]),
                                       (1.5, [0, storona, storona, storona, storona, storona], "otkryta")):
        z = 100.0 + (-rasst if vniz else rasst)
        p, pr = _dva_dnya_atr([100, 100, 100, 100, z, z], [100, 100, 100, z, z, z], atr, op6(**{pole: 1.0}), storona)
        assert p == ozhid_poz and pr == ozhid_pr, (rasst, p, pr)


@pytest.mark.parametrize("storona,pole,zakrytie", [(1, "stop_atr", 98.0), (-1, "stop_atr", 102.0),
                                                   (1, "cel_atr", 102.0), (-1, "cel_atr", 98.0)])
def test_zakrytie_rovno_na_urovne_stopa_ili_celi_vyhod_srabotal(storona, pole, zakrytie):
    """Закрытие ровно на цене входа ∓ 1·ATR (100 ∓ 2): условие нестрогое (≤ / ≥) — решение о выходе принято."""
    o = [100, 100, 100, zakrytie, zakrytie]
    _, poz, sd = odin(o, [100, 100, zakrytie, zakrytie, zakrytie], {0: (storona, 1.0)}, op6(**{pole: 1.0}))
    assert list(poz) == [0, storona, storona, 0, 0] and sd.iloc[0]["prichina"] == pole[:-4]
    vnutri = zakrytie + (0.01 if (storona > 0) == (pole == "stop_atr") else -0.01)       # на тик внутрь — выхода нет
    _, poz2, sd2 = odin(o, [100, 100, vnutri, vnutri, vnutri], {0: (storona, 1.0)}, op6(**{pole: 1.0}))
    assert list(poz2) == [0, storona, storona, storona, storona] and sd2.iloc[0]["prichina"] == "otkryta"
