"""K15-40, круг 40: 9 карточек `varianty/AR01.json … AR09.json` равны таблицам `KARTOCHKA_40.md`; все 9 читаются загрузчиком движка
(K57: `ves.po_sigme`, `razryv_otkr.otbor_po_itogu`, `razryv_otkr.pauza_bumagi`; K56: `ves.posle`; K55: `zapas_do_celi`; K48: `zapret_korotkih`, `porog_storon`; K43: `ili`);
база = AQ08 (всё его содержимое) с весом 2,6 / 2,2; новое поле — у обеих стратегий одинаково; хэши различны; толкования Р411… записаны.
Ожидание строится из текста карточки (разбор четырёх таблиц), не из JSON кругов; AQ08 берётся из файла только в тестах «база».
Счёта нет: только `variant.zagruzit`, `variant.hesh`. Мутанты: подмена поля, значения, стратегии, семейства — ловятся."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_40.md"
VAR = DOC / "varianty"
IDS = [f"AR{i:02d}" for i in range(1, 10)]
SEM = {"ves": "razryv_zapas_ves", "sg": "razryv_ves_sigma", "it": "razryv_itog", "pa": "razryv_pauza"}
OGOV = {"ves": "вариант веса до границы просадки: см. оговорку KARTOCHKA_40",
        "sg": "вариант размера по σ бумаги: см. оговорку KARTOCHKA_40",
        "it": "вариант отбора бумаг по прошлому итогу: см. оговорку KARTOCHKA_40",
        "pa": "вариант паузы по бумаге: см. оговорку KARTOCHKA_40"}
SLUZH = {"id", "opisanie", "semejstvo", "ogovorka"}
SEMID = ["ves"] + ["sg"] * 2 + ["it"] * 3 + ["pa"] * 3
MN = [2.6, 2.2]


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", "."))


def strok(blk):
    return [kletki(ln) for ln in blk.split("\n") if re.match(r"^\| AR\d\d \|", ln)]


def tablicy():
    """{id: dict(sem, ...)} — из четырёх таблиц карточки."""
    t = KARTA.read_text(encoding="utf-8")
    a = t.split("### Вес (семейство")[1].split("### Размер по σ")[0]
    b = t.split("### Размер по σ бумаги (семейство")[1].split("### Отбор по прошлому итогу")[0]
    c = t.split("### Отбор по прошлому итогу (семейство")[1].split("### Пауза по бумаге")[0]
    d = t.split("### Пауза по бумаге (семейство")[1].split("\nФайлы —")[0]
    r = {}
    for k in strok(a):
        assert len(k) == 2 and k[1] == "база круга", k
        r[k[0]] = dict(sem="ves")
    for k in strok(b):
        m = re.match(r"^`(obratno|pryamo)`, предел ([\d,]+)$", k[1])
        assert m and len(k) == 2, k
        r[k[0]] = dict(sem="sg", znak=m.group(1), predel=chislo(m.group(2)))
    for k in strok(c):
        assert len(k) == 2 and k[1].isdigit(), k
        r[k[0]] = dict(sem="it", m=int(k[1]))
    for k in strok(d):
        assert len(k) == 2 and k[1].isdigit(), k
        r[k[0]] = dict(sem="pa", k=int(k[1]))
    return r


def zag(hid):
    return json.loads((VAR / f"{hid}.json").read_text(encoding="utf-8"))


def ozhidanie(row, sid):
    """Набор правил S1 / S2: всё из AQ08, вес 2,6 / 2,2, плюс названное в строке — у обеих стратегий."""
    i = 0 if sid == "S1" else 1
    ro = {"sila": "z" if sid == "S1" else "polosa_doh", "okno": 20, "porog": 2.0, "maks": None, "stop": None, "cel": 0.5,
          "vyhod_vremya": None, "maks_signalov": 5, "otnositelno_indeksa": None, "otn_10": None}
    if sid == "S1":
        ro["ili"] = {"sila": "polosa_doh", "okno": 20, "porog": 2.0}
    ro["porog_storon"] = {"dlinnye": 2.5, "korotkie": 2.0}
    ro["zapret_korotkih"] = True
    ro["zapas_do_celi"] = 0.3
    ves = {"mnozhitel": MN[i], "posle": {"ishod": "ubytok", "dnej": 2, "koef": 0.5}}
    sem = row["sem"]
    if sem == "sg":
        ves["po_sigme"] = {"okno": 20, "znak": row["znak"], "predel": row["predel"]}
    elif sem == "it":
        ro["otbor_po_itogu"] = {"min_sdelok": row["m"]}
    elif sem == "pa":
        ro["pauza_bumagi"] = row["k"]
    return {"tf_signala": "10m", "tf_vhoda": "10m", "sessii": "osnovnaya", "napravleniya": "obe", "razryv_otkr": ro, "ves": ves,
            "trend": {"rezhim": "net"}, "vyhod": {"srednyaya": {"tip": "net"}, "atr_okno": 14, "pauza": 0},
            "parametry": {"rezhim": "postoyannye"}}


def sverit(hid, j, rows):
    """Список расхождений карточки j (dict) с ожиданием из таблицы карточки. Пусто — равна."""
    row, bad = rows[hid], []
    sem = row["sem"]
    if j.get("id") != hid:
        bad.append("id")
    if j.get("semejstvo") != SEM[sem]:
        bad.append("semejstvo")
    if j.get("ogovorka") != OGOV[sem]:
        bad.append("ogovorka")
    op = j.get("opisanie", "")
    if hid not in op or "`den = osnovnaya`" not in op or SEM[sem] not in op:
        bad.append("opisanie")
    if j.get("den") != "osnovnaya":
        bad.append("den")
    if j.get("dividendy") is not True:
        bad.append("dividendy")
    for sid in ("S1", "S2"):
        if j.get(sid) != ozhidanie(row, sid):
            bad.append(sid)
    if set(j) - SLUZH - {"dividendy", "den", "S1", "S2"}:
        bad.append("lishnee")
    return bad


def pozdnie_varianty():
    """Варианты кругов после 40-го — по спискам KARTOCHKA_N.json с N > 40."""
    return {h for f in VAR.glob("KARTOCHKA_*.json") if int(f.stem.split("_")[1]) > 40
            for h in json.loads(f.read_text(encoding="utf-8"))["varianty"]}


def test_tablicy_9_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = KARTA.read_text(encoding="utf-8")
    assert "Попытки № 1185–1202 (9 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 1185" in t and '"bez_luchshih_dnej": 3' in t
    assert "`ves.mnozhitel` 2,6 (S1) / 2,2 (S2)" in t
    assert [rows[h]["sem"] for h in IDS] == SEMID
    assert [(rows[h]["znak"], rows[h]["predel"]) for h in ("AR02", "AR03")] == [("obratno", 1.3), ("pryamo", 1.3)]
    assert [rows[h]["m"] for h in ("AR04", "AR05", "AR06")] == [2, 3, 5]
    assert [rows[h]["k"] for h in ("AR07", "AR08", "AR09")] == [2, 5, 10]


@pytest.mark.parametrize("hid", IDS)
def test_aq_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS)
def test_baza_aq08_vse_polya_i_ves(hid):
    """Всё, что есть в AQ08, есть в варианте; отличия — только вес 2,6 / 2,2 и названное поле."""
    j, aq = zag(hid), zag("AQ08")
    assert set(j) == set(aq) and all(j[k] == aq[k] for k in set(aq) - SLUZH - {"S1", "S2"})
    for i, sid in enumerate(("S1", "S2")):
        ro, ves = j[sid]["razryv_otkr"], j[sid]["ves"]
        for k, v in aq[sid]["razryv_otkr"].items():
            assert ro[k] == v, (hid, sid, k)
        for k in ("posle", "mnozhitel"):
            assert k in ves
        assert ves["posle"] == aq[sid]["ves"]["posle"] and ves["mnozhitel"] == MN[i] != aq[sid]["ves"]["mnozhitel"]
        assert ro["zapas_do_celi"] == 0.3 and ro["zapret_korotkih"] is True and ro["porog_storon"] == {"dlinnye": 2.5, "korotkie": 2.0}
        for k in ("trend", "vyhod", "parametry", "tf_signala", "tf_vhoda", "sessii", "napravleniya"):
            assert j[sid][k] == aq[sid][k]


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True and v.S1.sessii == v.S2.sessii == "osnovnaya"
    row = tablicy()[hid]
    for i, s in enumerate((v.S1, v.S2)):
        ro = s.razryv_otkr
        assert ro.zapret_korotkih is not None and ro.porog_storon is not None and ro.zapas_do_celi == 0.3 and ro.maks_signalov == 5
        assert s.ves.mnozhitel == MN[i]
        assert (s.ves.posle.ishod, s.ves.posle.dnej, s.ves.posle.koef) == ("ubytok", 2, 0.5)
        if row["sem"] == "sg":
            assert (s.ves.po_sigme.okno, s.ves.po_sigme.znak, s.ves.po_sigme.predel) == (20, row["znak"], row["predel"])
        else:
            assert s.ves.po_sigme is None
        assert (ro.otbor_po_itogu.min_sdelok if ro.otbor_po_itogu else None) == row.get("m")
        assert ro.pauza_bumagi == row.get("k")


def test_heshi_9_razlichny_i_otlichny_ot_baz():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 9, sorted(h.items())
    for baza in ("AJ03", "AK01", "AK12", "AL01", "AL06", "AM01", "AN04", "AO01", "AP01", "AP07", "AQ01", "AQ08"):
        assert variant.hesh(variant.zagruzit(VAR / f"{baza}.json")) not in h.values()


def test_spisok_i_klyuchi_kartochki_kruga_40():
    k = json.loads((VAR / "KARTOCHKA_40.json").read_text(encoding="utf-8"))
    assert k == {"karta": 40, "varianty": IDS, "popytka_nachalo": 1185, "opredelenie": "s_dividendami", "shkala": "kalendarnaya",
                 "bez_luchshih_dnej": 3}
    assert sorted(p.stem for p in VAR.glob("AR[0-9][0-9].json")) == IDS
    assert not (set(IDS) & pozdnie_varianty())


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_40_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(411, 411 + len(nomera))) and len(nomera) >= 7
    for tema in ("po_sigme", "otbor_po_itogu", "pauza_bumagi", "posle", "zapas_do_celi", "zapret_korotkih", "porog_storon", "обеих стратегий",
                 "mnozhitel", "AQ08", "`razryv_zapas_ves`", "`razryv_ves_sigma`", "`razryv_itog`", "`razryv_pauza`", "`razryv_otkr`",
                 "Р1–Р410", "1185", "K57", "AJ03", "bez_luchshih_dnej", "16,9", "2,6", "2,2", "0,01"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    ro = lambda sid, k, v: (lambda m: m[sid]["razryv_otkr"].__setitem__(k, v))
    ves = lambda sid, v: (lambda m: m[sid].__setitem__("ves", v))
    top = lambda k, v: (lambda m: m.__setitem__(k, v))
    pop = lambda sid, k: (lambda m: m[sid]["razryv_otkr"].pop(k))
    posle = {"ishod": "ubytok", "dnej": 2, "koef": 0.5}
    cases = [
        ("AR01", ves("S1", {"mnozhitel": 2.5, "posle": posle}), ["S1"]), ("AR01", ves("S2", {"mnozhitel": 2.6, "posle": posle}), ["S2"]),
        ("AR01", ves("S1", {"mnozhitel": 2.6}), ["S1"]), ("AR01", pop("S2", "zapas_do_celi"), ["S2"]),
        ("AR01", ro("S1", "pauza_bumagi", 2), ["S1"]), ("AR01", ro("S2", "otbor_po_itogu", {"min_sdelok": 2}), ["S2"]),
        ("AR02", ves("S1", {"mnozhitel": 2.6, "posle": posle, "po_sigme": {"okno": 20, "znak": "pryamo", "predel": 1.3}}), ["S1"]),
        ("AR02", ves("S2", {"mnozhitel": 2.2, "posle": posle, "po_sigme": {"okno": 20, "znak": "obratno", "predel": 1.15}}), ["S2"]),
        ("AR02", ves("S1", {"mnozhitel": 2.6, "posle": posle}), ["S1"]),
        ("AR03", ves("S2", {"mnozhitel": 2.2, "posle": posle, "po_sigme": {"okno": 40, "znak": "pryamo", "predel": 1.3}}), ["S2"]),
        ("AR03", ves("S1", {"mnozhitel": 2.6, "posle": posle, "po_sigme": {"okno": 20, "znak": "obratno", "predel": 1.3}}), ["S1"]),
        ("AR04", ro("S1", "otbor_po_itogu", {"min_sdelok": 3}), ["S1"]), ("AR04", pop("S2", "otbor_po_itogu"), ["S2"]),
        ("AR05", ro("S2", "otbor_po_itogu", {"min_sdelok": 5}), ["S2"]), ("AR05", ro("S1", "pauza_bumagi", 5), ["S1"]),
        ("AR06", ro("S1", "otbor_po_itogu", {"min_sdelok": 2}), ["S1"]), ("AR06", ves("S2", {"mnozhitel": 2.2}), ["S2"]),
        ("AR07", ro("S1", "pauza_bumagi", 5), ["S1"]), ("AR07", pop("S2", "pauza_bumagi"), ["S2"]),
        ("AR08", ro("S2", "pauza_bumagi", 10), ["S2"]), ("AR08", ro("S1", "cel", 0.25), ["S1"]),
        ("AR09", ro("S1", "pauza_bumagi", 2), ["S1"]), ("AR09", ves("S2", {"mnozhitel": 2.2, "posle": {**posle, "dnej": 1}}), ["S2"]),
        ("AR09", ro("S1", "ili", None), ["S1"]), ("AR09", ro("S2", "zapret_korotkih", False), ["S2"]),
        ("AR09", ro("S1", "porog_storon", {"dlinnye": 2.0, "korotkie": 2.0}), ["S1"]), ("AR08", ro("S2", "maks_signalov", 7), ["S2"]),
        ("AR07", lambda m: m["S1"].__setitem__("napravleniya", "dlinnye"), ["S1"]),
        ("AR06", top("den", "fajl"), ["den"]), ("AR06", top("dividendy", False), ["dividendy"]),
        ("AR01", top("semejstvo", "razryv_pauza"), ["semejstvo"]), ("AR04", top("semejstvo", "razryv_itog_x"), ["semejstvo"]),
        ("AR07", top("ogovorka", OGOV["it"]), ["ogovorka"]), ("AR01", top("id", "AR02"), ["id"]),
        ("AR01", top("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    for a, b in (("AR01", "AR07"), ("AR02", "AR03"), ("AR04", "AR05"), ("AR07", "AR08"), ("AR08", "AR09"), ("AR03", "AR06")):
        assert sverit(a, zag(b), rows) != []
