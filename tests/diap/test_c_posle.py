"""Ц11в: поля «после ядра» (C_KONTRAKT_DOP3.md, раздел 2): `vyhod_okno`, `stop_pct`, `predel_nochi`, `top_n` во втором правиле.

Настоящие модули Ц2, данные — синтетика (M10, 61 бар: D1 10:00…18:50 — индексы 0…53, D2 10:00…11:00 — 54…60); события подставляются
вместо `c_signaly.sobytiya` по бумаге и по началу окна входа (так различаются правила). Каталог модулей — C_DIAP_SKRIPTY (прогон мутаций).
Мутации (подкладываются в копии каталога): хвост по закрытию; стоп на баре пробоя; алфавит вместо силы; предел только по базе;
`null` в каноне; `top_n` второго правила не действует.
"""
import csv
import json
import os
import sys
from math import log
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
import c_signaly as S  # noqa: E402
import c_variant as V  # noqa: E402
import test_c_c4 as C4  # noqa: E402

KOM = 0.0005
D1, D2 = "2021-03-01", "2021-03-02"
REESTR = Path(__file__).resolve().parents[2] / "docs/plany/diap/cel/reestr.csv"
NOCH = {"strategiya": "S6", "tf": "M10", "perenos": True, "derzhat_dnej": 1, "vyhod_uroven": False, "storony": "long"}


@pytest.fixture(autouse=True)
def _svoi_moduli(monkeypatch):
    for imya, m in (("c_variant", V), ("c_signaly", S), ("c_ispolnenie", E), ("c_dvizhok", D), ("c_otbor", O), ("c_posle", P)):
        monkeypatch.setitem(sys.modules, imya, m)


def vremya(bez=()):
    vr = list(pd.date_range(f"{D1} 10:00", f"{D1} 18:50", freq="10min")) + list(pd.date_range(f"{D2} 10:00", f"{D2} 11:00", freq="10min"))
    return [v for i, v in enumerate(vr) if i not in bez]


def ceny(d1=100.0, d2=None, bez=()):
    """Цена D1 — d1; D2 — список цен баров (по умолчанию как d1). Открытие = закрытие (только разрывы)."""
    c = np.r_[np.full(54, d1), np.full(7, d1) if d2 is None else np.asarray(d2, float)]
    c = np.delete(c, list(bez))
    return c, c.copy()


def lenta(o, c, bez=()):
    return C4.kadry(vremya(bez), o, c)


def schet(monkeypatch, dfs, op, spec):
    """spec: {начало окна входа правила: {бумага: {индекс бара: (знак, сила)}}}; возвращает (rynok, poz, sdelki, rezultat)."""
    r = C4.rynok_iz(dfs)
    r["tf"] = "M10"
    tab = {(id(r["bary"][tk]), okno): C4.ev(len(r["bary"][tk]), sp) for okno, po_bum in spec.items() for tk, sp in po_bum.items()}

    def sobytiya(bary, op_k):
        return tab.get((id(bary), op_k["okno_vhoda"][0]), C4.ev(len(bary)))

    monkeypatch.setattr(S, "sobytiya", sobytiya)
    rez = D.poschitat(r, op, s_poziciyami=True)
    poz = {tk: g["poz"].to_numpy() for tk, g in rez["pozicii"].groupby("ticker")}
    return r, poz, rez["sdelki"], rez


def net_ruchnoj(o, c, poz, kom=KOM):
    t, prev = 0.0, 0.0
    for i in range(len(poz)):
        if i and prev:
            t += prev * log(o[i] / c[i - 1])
        t += poz[i] * log(c[i] / o[i]) - kom * abs(poz[i] - prev)
        prev = poz[i]
    return t


def op_okno(**kw):
    return {**NOCH, "vremya_vyhoda": "10:00", "okno_vhoda": ["12:00", "17:00"], "vyhod_okno": ["10:00", "10:30"], **kw}


# ---------- vyhod_okno ----------

def test_tri_doli_10_00_10_10_10_20_rezultat_po_srednej_komissiya_odnoj_storony(monkeypatch):
    c = np.r_[np.full(54, 100.0), [110.0, 120.0, 130.0, 130.0, 130.0, 130.0, 130.0]]
    r, poz, sd, rez = schet(monkeypatch, {"A": lenta(c, c)}, op_okno(), {"12:00": {"A": {30: (1, 1.0)}}})
    ozhid = np.zeros(61)
    ozhid[31:54], ozhid[54], ozhid[55] = 1.0, 2 / 3, 1 / 3
    np.testing.assert_allclose(poz["A"], ozhid, atol=1e-12)
    d = rez["dni"]
    assert d["komissiya"].sum() == pytest.approx(2 * KOM, abs=1e-12) and d["vhody"].sum() == 1   # вход + одна сторона выхода (в сумме)
    assert d["net"].sum() == pytest.approx(net_ruchnoj(c, c, ozhid), abs=1e-12)
    s = sd.iloc[0]
    assert len(sd) == 1 and s["prichina"] == "vremya" and s["vyhod"] == pd.Timestamp(f"{D2} 10:20") and s["cena_vyhoda"] == 130
    assert s["rezultat"] == pytest.approx(d["net"].sum(), abs=1e-12)
    assert E.chislo_vynuzhdennyh(sd, "10:00") == 0


def test_bez_okna_vyhod_celikom_kak_v_yadre_kontrol(monkeypatch):
    c = np.r_[np.full(54, 100.0), [110.0, 120.0, 130.0, 130.0, 130.0, 130.0, 130.0]]
    _, poz, _, _ = schet(monkeypatch, {"A": lenta(c, c)}, op_okno(vyhod_okno=None), {"12:00": {"A": {30: (1, 1.0)}}})
    assert poz["A"][53] == 1 and not poz["A"][54:].any()


def test_net_bara_10_10_dolya_uhodit_po_otkrytiyu_sleduyushchego_bara(monkeypatch):
    o, c = ceny(100.0, [110.0, 125.0, 130.0, 130.0, 130.0, 130.0, 130.0], bez=(55,))
    _, poz, _, _ = schet(monkeypatch, {"A": lenta(o, c, bez=(55,))}, op_okno(), {"12:00": {"A": {30: (1, 1.0)}}})
    assert poz["A"][54] == pytest.approx(2 / 3) and not poz["A"][55:].any()    # бары: 10:00 (54), 10:20 (55)


def test_vyhod_vne_okna_celikom(monkeypatch):
    """Окно 10:00–10:30, а выход ядра по `vremya_vyhoda` = 10:00 при дне без баров 10:00…10:20 не растягивается: бар 10:30 вне окна."""
    vr = [v for v in vremya() if not (v.day == 2 and v.hour == 10 and v.minute < 30)]
    n = len(vr)
    c = np.full(n, 100.0)
    r = C4.rynok_iz({"A": C4.kadry(vr, c, c)})
    r["tf"] = "M10"
    ev = C4.ev(n, {30: (1, 1.0)})
    monkeypatch.setattr(S, "sobytiya", lambda b, o: ev)
    rez = D.poschitat(r, op_okno(), s_poziciyami=True)
    poz = rez["pozicii"]["poz"].to_numpy()
    assert poz[53] == 1 and poz[54] == 0                      # первый бар D2 — 10:30, вне окна [10:00, 10:30)


# ---------- stop_pct ----------

def op_stop(**kw):
    return {**NOCH, "vremya_vyhoda": "10:30", "stop_pct": 5.0, **kw}


def test_stop_s_razryvom_zakrytie_pervogo_bara_dnya_vyhod_po_otkrytiyu_vtorogo(monkeypatch):
    o, c = ceny(100.0, np.full(7, 90.0))
    dfs = {"A": lenta(o, c)}
    _, poz, sd, rez = schet(monkeypatch, dfs, op_stop(), {"10:00": {"A": {30: (1, 1.0)}}})
    assert poz["A"][54] == 1 and poz["A"][55] == 0 and not poz["A"][55:].any()    # разрыв достаётся позиции; выход — 10:10
    s = sd.iloc[0]
    assert s["prichina"] == "stop" and s["vyhod"] == pd.Timestamp(f"{D2} 10:10")
    assert rez["dni"]["net"].sum() == pytest.approx(net_ruchnoj(o, c, poz["A"]), abs=1e-12)
    assert s["rezultat"] < log(0.9) + 1e-9
    _, poz0, sd0, _ = schet(monkeypatch, dfs, op_stop(stop_pct=None), {"10:00": {"A": {30: (1, 1.0)}}})   # контроль: без стопа — выход 10:30
    assert poz0["A"][56] == 1 and not poz0["A"][57:].any() and sd0.iloc[0]["prichina"] == "vremya"


def test_stop_na_bare_proboya_pozitsiya_derzhitsya_do_otkrytiya_sleduyushchego(monkeypatch):
    c = np.r_[np.full(40, 100.0), np.full(14, 94.0), np.full(7, 94.0)]    # пробой на закрытии бара 40 (индекс)
    o = np.r_[np.full(40, 100.0), [100.0], np.full(20, 94.0)]
    _, poz, sd, _ = schet(monkeypatch, {"A": lenta(o, c)}, op_stop(), {"10:00": {"A": {30: (1, 1.0)}}})
    assert poz["A"][40] == 1 and poz["A"][41] == 0 and poz["A"][31] == 1
    assert sd.iloc[0]["prichina"] == "stop" and sd.iloc[0]["cena_vyhoda"] == 94.0


@pytest.mark.parametrize("zakr, srabotal", [(95.01, False), (94.99, True)])
def test_stop_granica_95_procentov(monkeypatch, zakr, srabotal):
    c = np.r_[np.full(40, 100.0), np.full(21, zakr)]
    o = np.r_[np.full(41, 100.0), np.full(20, zakr)]
    _, poz, _, _ = schet(monkeypatch, {"A": lenta(o, c)}, op_stop(vremya_vyhoda="10:10"), {"10:00": {"A": {30: (1, 1.0)}}})
    assert (poz["A"][41] == 0) == srabotal


def test_stop_korotkaya_zerkalno(monkeypatch):
    o, c = ceny(100.0, np.full(7, 108.0))
    _, poz, sd, _ = schet(monkeypatch, {"A": lenta(o, c)}, op_stop(storony="obe"), {"10:00": {"A": {30: (-1, 1.0)}}})
    assert poz["A"][54] == -1 and poz["A"][55] == 0 and sd.iloc[0]["prichina"] == "stop" and sd.iloc[0]["storona"] == "short"


def test_stop_ne_menyaet_pozicii_do_probitiya_porcha_posle_T(monkeypatch):
    """Порча баров после T не меняет позиции до T (нет заглядывания вперёд)."""
    o, c = ceny(100.0, np.full(7, 90.0))
    T = 56
    o2, c2 = o.copy(), c.copy()
    o2[T:], c2[T:] = 50.0, 200.0
    _, p1, _, _ = schet(monkeypatch, {"A": lenta(o, c)}, op_stop(), {"10:00": {"A": {30: (1, 1.0)}}})
    _, p2, _, _ = schet(monkeypatch, {"A": lenta(o2, c2)}, op_stop(), {"10:00": {"A": {30: (1, 1.0)}}})
    np.testing.assert_array_equal(p1["A"][:T], p2["A"][:T])


# ---------- predel_nochi ----------

def dfs3():
    o, c = ceny(100.0)
    return {t: lenta(o, c) for t in "ABC"}


def op_predel(n=2, **kw):
    vt = {"opisanie": {"perenos": True, "derzhat_dnej": 1, "vremya_vyhoda": "18:00", "vyhod_uroven": False,
                       "okno_vhoda": ["17:00", "18:00"], "storony": "long"}}
    return {**NOCH, "okno_vhoda": ["16:00", "18:00"], "predel_nochi": n, **kw}, vt


def test_tri_vhoda_v_18_00_pri_N_2_dva_silnejshih_schet_cherez_oba_pravila(monkeypatch):
    op, vt = op_predel(2)
    spec = {"16:00": {"A": {47: (1, 1.0)}, "B": {47: (1, 3.0)}}, "17:00": {"C": {47: (1, 2.0)}}}
    r, poz, sd, _ = schet(monkeypatch, dfs3(), {**op, "vtoroe": vt}, spec)
    assert not poz["A"].any()                                # самая слабая (1,0) обнулена целиком
    assert poz["B"][48] == 1 and poz["C"][48] == 1           # B — базовое правило, C — второе: считаются вместе
    assert sorted(sd["ticker"]) == ["B", "C"]
    _, poz3, sd3, _ = schet(monkeypatch, dfs3(), {**op_predel(3)[0], "vtoroe": vt}, spec)   # контроль: N = 3 — берутся все
    assert all(poz3[t][48] == 1 for t in "ABC")


def test_predel_ravnaya_sila_po_alfavitu(monkeypatch):
    op, vt = op_predel(2)
    spec = {"16:00": {t: {47: (1, 1.0)} for t in "ABC"}}
    _, poz, _, _ = schet(monkeypatch, dfs3(), op, spec)
    assert poz["A"][48] == 1 and poz["B"][48] == 1 and not poz["C"].any()


def test_predel_mesto_osvobozhdaetsya_posle_vyhoda_i_ne_osvobozhdaetsya_poka_derzhitsya(monkeypatch):
    o, c = ceny(100.0)
    dfs = {t: lenta(o, c) for t in "AB"}
    op, _ = op_predel(1, vremya_vyhoda="10:10", okno_vhoda=["12:00", "18:00"])
    _, poz, _, _ = schet(monkeypatch, dfs, op, {"12:00": {"A": {12: (1, 1.0)}, "B": {56: (1, 1.0)}}})
    assert poz["A"][13] == 1 and poz["B"][57] == 1             # A вышла по открытию 10:10 (индекс 55) — место свободно к 10:30 дня D2
    _, poz2, _, _ = schet(monkeypatch, dfs, op, {"12:00": {"A": {12: (1, 1.0)}, "B": {40: (1, 1.0)}}})
    assert poz2["A"][13] == 1 and not poz2["B"].any()          # A ещё держит ночь — B отклонена целиком


def test_predel_ves_1_N_razmer_17_na_predel(monkeypatch):
    op, _ = op_predel(2, ves="1/N")
    r, poz, _, rez = schet(monkeypatch, dfs3(), op, {"16:00": {"A": {47: (1, 1.0)}, "B": {47: (1, 3.0)}, "C": {47: (1, 2.0)}}})
    assert poz["B"][48] == pytest.approx(8.5) and poz["C"][48] == pytest.approx(8.5) and not poz["A"].any()


def test_predel_porcha_posle_T_poziciya_do_T_ta_zhe(monkeypatch):
    op, _ = op_predel(2)
    spec = {"16:00": {"A": {47: (1, 1.0)}, "B": {47: (1, 3.0)}, "C": {47: (1, 2.0)}}}
    d1 = dfs3()
    o, c = ceny(100.0, np.full(7, 90.0))
    d2 = {t: lenta(o, c) for t in "ABC"}
    _, p1, _, _ = schet(monkeypatch, d1, op, spec)
    _, p2, _, _ = schet(monkeypatch, d2, op, spec)
    for t in "ABC":
        np.testing.assert_array_equal(p1[t][:54], p2[t][:54])


# ---------- top_n во втором правиле (умолчание 7, раздел 9) ----------

def test_vtoroe_top_n_2_pri_treh_odnovremennyh_sobytiyah_dve_silnejshie(monkeypatch):
    vt = {"opisanie": {"perenos": True, "derzhat_dnej": 1, "vremya_vyhoda": "18:00", "vyhod_uroven": False,
                       "okno_vhoda": ["12:00", "17:00"], "storony": "long", "top_n": 2}}
    spec = {"12:00": {"A": {30: (1, 1.0)}, "B": {30: (1, 3.0)}, "C": {30: (1, 2.0)}}}
    _, poz, _, _ = schet(monkeypatch, dfs3(), {**NOCH, "okno_vhoda": ["16:00", "18:00"], "vtoroe": vt}, spec)
    assert poz["B"][31] == 1 and poz["C"][31] == 1 and not poz["A"].any()
    assert poz["B"].max() == 1                                  # размер не зависит от top_n (ves второго правила запрещён)


# ---------- c_variant: поля, канон, отказы ----------

def kanon_s6(**kw):
    return V.normalizovat({"strategiya": "S6", "tf": "M10", **kw})


def test_novye_polya_pri_umolchanii_v_kanon_ne_pishutsya():
    for s in ("S5", "S6"):
        k = V.normalizovat({"strategiya": s})
        assert not set(V.NOVYE_POLYA) & set(k)
    k = V.normalizovat({"strategiya": "S5", "sila_po": "otkl", "urovni_vid": "klass", "urovni_period": "den", "stop_pct": None})
    assert k == V.normalizovat({"strategiya": "S5"})
    vt = V.normalizovat({"strategiya": "S6", "storony": "long", "vtoroe": {"opisanie": {"storony": "long"}}})["vtoroe"]
    assert "top_n" not in vt["opisanie"] and "vyhod_okno" not in vt["opisanie"]


def test_hashi_vsekh_strok_reestra_prezhnie():
    if not REESTR.exists():
        pytest.skip("нет реестра")
    stroki = list(csv.DictReader(REESTR.open(encoding="utf-8")))
    assert stroki and [r["nomer"] for r in stroki if V.hash_opisaniya(json.loads(r["opisanie"])) != r["hash"]] == []


def test_normalizaciya_idempotentna_s_novymi_polyami():
    op = {**NOCH, "okno_vhoda": ["12:00", "17:00"], "vremya_vyhoda": "10:00", "vyhod_okno": ["10:00", "10:30"], "stop_pct": 3,
          "predel_nochi": 4, "sila_po": "obem", "ves": "1/N", "filtr_obem_vremya": {"k": 1.5, "dnej": 20}}
    k = V.normalizovat(op)
    assert V.normalizovat(k) == k and k["stop_pct"] == 3.0 and k["predel_nochi"] == 4 and k["ves"] == "1/N"
    assert V.hash_opisaniya(op) != V.hash_opisaniya({k_: v for k_, v in op.items() if k_ != "stop_pct"})


def test_s5_urovni_i_semejstva():
    k = V.normalizovat({"strategiya": "S5", "urovni": ["R3", "P", "S3"], "urovni_vid": "fibo", "urovni_period": "ned"})
    assert k["urovni"] == ["S3", "P", "R3"] and k["urovni_vid"] == "fibo" and k["urovni_period"] == "ned"
    assert V.normalizovat({"strategiya": "S5", "urovni": ["R2", "S2"]})["urovni"] == ["S2", "R2"]


OKNO = {"perenos": True, "derzhat_dnej": 1, "vremya_vyhoda": "10:00", "okno_vhoda": ["12:00", "17:00"], "storony": "long"}
OTKAZY = [
    {"strategiya": "S6", "tf": "H1", **OKNO, "vyhod_okno": ["10:00", "10:30"]},                       # H1: 10:30 не кратно часу
    {"strategiya": "S6", "tf": "M10", **OKNO, "vyhod_okno": ["10:00", "10:10"]},                      # n = 1
    {"strategiya": "S6", "tf": "M10", **OKNO, "vyhod_okno": ["10:00", "11:10"]},                      # n = 7
    {"strategiya": "S6", "tf": "M10", **OKNO, "vyhod_okno": ["10:05", "10:25"], "vremya_vyhoda": "10:05"},  # не кратно бару
    {"strategiya": "S6", "tf": "M10", **OKNO, "vyhod_okno": ["10:10", "10:40"]},                      # vremya_vyhoda ≠ начало окна
    {"strategiya": "S6", "tf": "M10", **{k: v for k, v in OKNO.items() if k != "vremya_vyhoda"}, "vyhod_okno": ["18:00", "18:30"]},  # не задано явно
    {"strategiya": "S6", "tf": "M10", **dict(OKNO, perenos=False, derzhat_dnej=None), "vyhod_okno": ["10:00", "10:30"]},
    {"strategiya": "S6", "tf": "M10", **dict(OKNO, derzhat_dnej=None), "vyhod_okno": ["10:00", "10:30"]},
    {"strategiya": "S6", "tf": "M10", **dict(OKNO, okno_vhoda=["10:00", "17:00"]), "vyhod_okno": ["10:00", "10:30"]},  # okno_vhoda[0] + бар < b
    {"strategiya": "S6", "tf": "M10", "stop_pct": 0}, {"strategiya": "S6", "stop_pct": 50.5}, {"strategiya": "S6", "stop_pct": "5"},
    {"strategiya": "S6", **OKNO, "storony": "long", "vtoroe": {"opisanie": {"stop_pct": 3}}},
    {"strategiya": "S6", **OKNO, "storony": "long", "vtoroe": {"opisanie": {"predel_nochi": 3}}},
    {"strategiya": "S6", **OKNO, "storony": "long", "vtoroe": {"opisanie": {"sila_po": "obem"}}},
    {"strategiya": "S6", "predel_nochi": 3},                                                           # нет ночного правила
    {"strategiya": "S6", **OKNO, "predel_nochi": 0}, {"strategiya": "S6", **OKNO, "predel_nochi": 18},
    {"strategiya": "S6", "sila_po": "sila"}, {"strategiya": "S6", "ves": "1/N"},
    {"strategiya": "S6", "filtr_obem_vremya": {"k": 0, "dnej": 20}}, {"strategiya": "S6", "filtr_obem_vremya": {"k": 1, "dnej": 4}},
    {"strategiya": "S6", "filtr_obem_vremya": {"k": 1, "dnej": 61}}, {"strategiya": "S6", "filtr_obem_vremya": {"k": 1}},
    {"strategiya": "S6", "urovni_vid": "fibo"}, {"strategiya": "S5", "urovni_vid": "lunnyj"}, {"strategiya": "S5", "urovni_period": "god"},
    {"strategiya": "S5", "urovni": ["R4"]},
    {"strategiya": "S6", **OKNO, "storony": "long", "vybor": {"kandidaty": [{"stop_pct": 3}, {"stop_pct": 4}], "po": "vse",
                                                             "okno_dnej": 60, "shag": "god", "kriterij": "sharp"}},
    {"strategiya": "S6", **OKNO, "predel_nochi": 2, "vybor": {"kandidaty": [{"filtr_obem": 1.0}, {"filtr_obem": 2.0}], "po": "vse",
                                                               "okno_dnej": 60, "shag": "god", "kriterij": "sharp"}},
]


@pytest.mark.parametrize("opisanie", OTKAZY, ids=range(len(OTKAZY)))
def test_otkaz_polya(opisanie):
    with pytest.raises(V.OtkazVarianta):
        V.normalizovat(opisanie)


def test_dopustimye_mesta_novyh_poley():
    V.normalizovat({"strategiya": "S6", "tf": "M10", **OKNO, "vtoroe": {"opisanie": {**OKNO, "vyhod_okno": ["10:00", "10:30"]}}})
    V.normalizovat({"strategiya": "S6", "storony": "long", "vtoroe": {"opisanie": {"storony": "long", "filtr_obem_vremya": {"k": 1.2, "dnej": 10}}}})
    V.normalizovat({"strategiya": "S6", "vybor": {"kandidaty": [{"filtr_obem_vremya": {"k": 1.0, "dnej": 5}}, {"filtr_obem": 1.0}],
                                                  "po": "vse", "okno_dnej": 60, "shag": "god", "kriterij": "sharp"}})
    V.normalizovat({"strategiya": "S6", **OKNO, "ves": "1/N", "predel_nochi": 2})
    V.normalizovat({"strategiya": "S6", "storony": "long", "perenos": False,
                    "vtoroe": {"opisanie": {**OKNO, "storony": "long"}}, "predel_nochi": 3})   # ночное правило — второе
