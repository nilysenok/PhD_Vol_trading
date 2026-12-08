"""K15-33, круг 33: 12 карточек `varianty/AK01.json … AK12.json` равны таблицам `KARTOCHKA_33.md`; все 12 читаются загрузчиком движка
(K49: `ves.po_sile`, `uderzhanie_dnej`, `vtoroj_den`; K48: `zapret_korotkih`, `porog_storon`, `filtr_dlinnyh`; K39: `ves`; K43: `ili`);
база = AJ03 плюс `zapret_korotkih` у обеих стратегий, отличие — только названное; хэши различны; толкования Р358… записаны.
Ожидание строится из текста карточки (разбор пяти таблиц), не из JSON кругов; AJ03 берётся из файла только в тесте «отличается от».
Счёта нет: только `variant.zagruzit`, `variant.hesh`. Мутанты: подмена поля, значения, стратегии, семейства — ловятся."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_33.md"
VAR = DOC / "varianty"
IDS = [f"AK{i:02d}" for i in range(1, 13)]
SEM = {"ves": "razryv_storon_ves", "sila": "razryv_ves_po_sile", "uder": "razryv_uderzhanie", "vtor": "razryv_vtoroj_den",
       "baza": "razryv_porog_storon"}
OGOV = {"ves": "вариант веса при порогах сторон: см. оговорку KARTOCHKA_33",
        "sila": "вариант размера сделки по силе сигнала: см. оговорку KARTOCHKA_33",
        "uder": "вариант удержания позиции через ночь: см. оговорку KARTOCHKA_33",
        "vtor": "вариант входа второго дня: см. оговорку KARTOCHKA_33",
        "baza": "вариант уточнения базы порогов сторон: см. оговорку KARTOCHKA_33"}
SLUZH = {"id", "opisanie", "semejstvo", "ogovorka"}
NOVYE = ("uderzhanie_dnej", "vtoroj_den", "filtr_dlinnyh")


def tekst():
    return KARTA.read_text(encoding="utf-8")


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", "."))


def strok(blk, n):
    out = []
    for ln in blk.split("\n"):
        if re.match(r"^\| AK\d\d \|", ln):
            k = kletki(ln)
            assert len(k) == n, ln
            out.append(k)
    return out


def tablicy():
    """{id: dict(sem, ...)} — из пяти таблиц карточки."""
    t = tekst()
    a = t.split("### Вес (семейство")[1].split("### Размер по силе")[0]
    b = t.split("### Размер по силе")[1].split("### Удержание через ночь")[0]
    c = t.split("### Удержание через ночь")[1].split("### Вход второго дня")[0]
    d = t.split("### Вход второго дня")[1].split("### Уточнение базы")[0]
    e = t.split("### Уточнение базы")[1].split("\nФайлы — ")[0]
    r = {}
    for k in strok(a, 3):
        r[k[0]] = dict(sem="ves", v1=chislo(k[1]), v2=chislo(k[2]))
    for k in strok(b, 2):
        m = re.match(r"^`maks` ([\d,]+)$", k[1])
        s = re.match(r"^`stupen`: от ([\d,]+) — × ([\d,]+)$", k[1])
        assert m or s, k
        ps = {"maks": chislo(m.group(1))} if m else {"stupen": {"ot": chislo(s.group(1)), "mnozhitel": chislo(s.group(2))}}
        r[k[0]] = dict(sem="sila", ps=ps)
    for k in strok(c, 2):
        r[k[0]] = dict(sem="uder", n=int(k[1]))
    for k in strok(d, 2):
        r[k[0]] = dict(sem="vtor", vid=k[1].strip("`"))
    for k in strok(e, 2):
        f = re.match(r"^\+ `filtr_dlinnyh` `(\w+)` (\d+)$", k[1])
        ms = re.match(r"^`maks_signalov` (\d+)$", k[1])
        assert f or ms, k
        r[k[0]] = dict(sem="baza", ff={"vid": f.group(1), "okno": int(f.group(2))} if f else None, ms=int(ms.group(1)) if ms else 5)
    return r


def zag(hid, papka=VAR):
    return json.loads((papka / f"{hid}.json").read_text(encoding="utf-8"))


def ozhidanie(row, sid):
    """Набор правил S1 / S2: база AJ03 плюс `zapret_korotkih`, плюс названное в строке таблицы карточки."""
    ro = {"sila": "z" if sid == "S1" else "polosa_doh", "okno": 20, "porog": 2.0, "maks": None, "stop": None, "cel": 0.5,
          "vyhod_vremya": None, "maks_signalov": 5, "otnositelno_indeksa": None, "otn_10": None}
    if sid == "S1":
        ro["ili"] = {"sila": "polosa_doh", "okno": 20, "porog": 2.0}
    ro["porog_storon"] = {"dlinnye": 2.5, "korotkie": 2.0}
    ro["zapret_korotkih"] = True
    m = {"tf_signala": "10m", "tf_vhoda": "10m", "sessii": "osnovnaya", "napravleniya": "obe", "razryv_otkr": ro,
         "trend": {"rezhim": "net"}, "vyhod": {"srednyaya": {"tip": "net"}, "atr_okno": 14, "pauza": 0},
         "parametry": {"rezhim": "postoyannye"}}
    sem = row["sem"]
    if sem == "ves":
        m["ves"] = {"mnozhitel": row["v1"] if sid == "S1" else row["v2"]}
    elif sem == "sila":
        m["ves"] = {"po_sile": copy.deepcopy(row["ps"])}
    elif sem == "uder":
        ro["uderzhanie_dnej"] = row["n"]
    elif sem == "vtor":
        ro["vtoroj_den"] = row["vid"]
    else:
        ro["maks_signalov"] = row["ms"]
        if row["ff"]:
            ro["filtr_dlinnyh"] = dict(row["ff"])
    return m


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
    """Варианты кругов после 33-го — по спискам KARTOCHKA_N.json с N > 33."""
    return {h for f in VAR.glob("KARTOCHKA_*.json") if int(f.stem.split("_")[1]) > 33
            for h in json.loads(f.read_text(encoding="utf-8"))["varianty"]}


def bez_novyh(s):
    s = copy.deepcopy(s)
    for k in NOVYE:
        s["razryv_otkr"].pop(k, None)
    s["razryv_otkr"]["maks_signalov"] = 5
    s.pop("ves", None)
    return s


def test_tablicy_12_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = tekst()
    assert "Попытки № 1041–1064 (12 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 1041" in t and '"bez_luchshih_dnej": 3' in t
    assert [rows[h]["sem"] for h in IDS] == ["ves"] * 2 + ["sila"] * 3 + ["uder"] * 2 + ["vtor"] * 2 + ["baza"] * 3
    assert [(rows[h]["v1"], rows[h]["v2"]) for h in IDS[:2]] == [(2.0, 1.6), (2.2, 1.8)]
    assert [rows[h]["ps"] for h in IDS[2:5]] == [{"maks": 1.5}, {"maks": 2.0}, {"stupen": {"ot": 3.0, "mnozhitel": 2.0}}]
    assert [rows[h]["n"] for h in IDS[5:7]] == [1, 2] and [rows[h]["vid"] for h in IDS[7:9]] == ["dobavit", "tolko"]
    assert [(rows[h]["ff"], rows[h]["ms"]) for h in IDS[9:]] == [({"vid": "trend", "okno": 200}, 5), (None, 3), (None, 7)]
    assert all(f"`{s}`" in t for s in SEM.values() if s != "razryv_storon_ves") and "`razryv_storon_ves`" in t


@pytest.mark.parametrize("hid", IDS)
def test_ak_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS)
def test_baza_aj03_plus_zapret_i_izmenenie_tolko_nazvannoe(hid):
    j, aj = zag(hid), zag("AJ03")
    row = tablicy()[hid]
    assert set(j) == set(aj) and all(j[k] == aj[k] for k in set(aj) - SLUZH - {"S1", "S2"})
    for sid in ("S1", "S2"):
        s = copy.deepcopy(bez_novyh(j[sid]))
        assert s["razryv_otkr"].pop("zapret_korotkih") is True           # запрет — у обеих стратегий
        assert s == aj[sid]                                              # остальное тождественно AJ03
        ro = j[sid]["razryv_otkr"]
        nazv = {"uder": {"uderzhanie_dnej"}, "vtor": {"vtoroj_den"}}.get(row["sem"], set())
        if row["sem"] == "baza" and row["ff"]:
            nazv = {"filtr_dlinnyh"}
        assert {k for k in NOVYE if k in ro} == nazv
        assert (("ves" in j[sid]) is (row["sem"] in ("ves", "sila")))   # вес — только AK01–AK05


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True and v.S1.sessii == v.S2.sessii == "osnovnaya"
    i = IDS.index(hid)
    assert v.S1.razryv_otkr.sila == "z" and v.S2.razryv_otkr.sila == "polosa_doh"
    assert v.S1.razryv_otkr.ili is not None and v.S2.razryv_otkr.ili is None
    assert (v.S1.ves is not None) is (i < 5) and (v.S2.ves is not None) is (i < 5)
    for sid in (v.S1, v.S2):
        ro = sid.razryv_otkr
        assert ro.zapret_korotkih is not None and ro.porog_storon is not None
        assert (ro.uderzhanie_dnej is not None) is (5 <= i < 7)
        assert (ro.vtoroj_den is not None) is (7 <= i < 9)
        assert (ro.filtr_dlinnyh is not None) is (i == 9)
        assert ro.maks_signalov == {10: 3, 11: 7}.get(i, 5)


def test_heshi_12_razlichny_i_otlichny_ot_baz():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 12, sorted(h.items())
    for baza in ("AJ01", "AJ03"):
        assert variant.hesh(variant.zagruzit(VAR / f"{baza}.json")) not in h.values()


def test_spisok_i_klyuchi_kartochki_kruga_33():
    k = json.loads((VAR / "KARTOCHKA_33.json").read_text(encoding="utf-8"))
    assert k == {"karta": 33, "varianty": IDS, "popytka_nachalo": 1041, "opredelenie": "s_dividendami", "shkala": "kalendarnaya",
                 "bez_luchshih_dnej": 3}
    assert sorted(p.stem for p in VAR.glob("AK[0-9][0-9].json")) == IDS
    assert not (set(IDS) & pozdnie_varianty())


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_33_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(358, 358 + len(nomera))) and len(nomera) >= 8
    for tema in ("po_sile", "uderzhanie_dnej", "vtoroj_den", "zapret_korotkih", "porog_storon", "filtr_dlinnyh", "обеих стратегий",
                 "`razryv_storon_ves`", "`razryv_ves_po_sile`", "`razryv_uderzhanie`", "`razryv_vtoroj_den`", "`razryv_porog_storon`",
                 "`razryv_otkr`", "Р1–Р357", "1041", "K49", "AJ03", "AJ01", "bez_luchshih_dnej", "porog", "ili"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    s = lambda sid, k, v: (lambda m: m[sid]["razryv_otkr"].__setitem__(k, v))
    top = lambda k, v: (lambda m: m.__setitem__(k, v))
    ves = lambda sid, v: (lambda m: m[sid].__setitem__("ves", v))
    pop = lambda sid, k: (lambda m: m[sid]["razryv_otkr"].pop(k))
    napr = lambda sid, v: (lambda m: m[sid].__setitem__("napravleniya", v))
    cases = [
        ("AK01", ves("S1", {"mnozhitel": 2.2}), ["S1"]), ("AK01", ves("S2", {"mnozhitel": 1.8}), ["S2"]),
        ("AK02", ves("S1", {"mnozhitel": 2.0}), ["S1"]), ("AK02", lambda m: m["S2"].pop("ves"), ["S2"]),
        ("AK01", pop("S1", "zapret_korotkih"), ["S1"]), ("AK01", s("S2", "zapret_korotkih", False), ["S2"]),
        ("AK03", ves("S1", {"po_sile": {"maks": 2.0}}), ["S1"]), ("AK03", ves("S2", {"mnozhitel": 1.5}), ["S2"]),
        ("AK04", ves("S2", {"po_sile": {"maks": 1.5}}), ["S2"]), ("AK04", lambda m: m["S1"].pop("ves"), ["S1"]),
        ("AK05", ves("S1", {"po_sile": {"stupen": {"ot": 2.5, "mnozhitel": 2.0}}}), ["S1"]),
        ("AK05", ves("S2", {"po_sile": {"stupen": {"ot": 3.0, "mnozhitel": 1.5}}}), ["S2"]),
        ("AK05", ves("S1", {"po_sile": {"maks": 2.0}}), ["S1"]),
        ("AK06", s("S1", "uderzhanie_dnej", 2), ["S1"]), ("AK06", pop("S2", "uderzhanie_dnej"), ["S2"]),
        ("AK07", s("S2", "uderzhanie_dnej", 1), ["S2"]), ("AK07", s("S1", "vtoroj_den", "dobavit"), ["S1"]),
        ("AK08", s("S1", "vtoroj_den", "tolko"), ["S1"]), ("AK08", pop("S2", "vtoroj_den"), ["S2"]),
        ("AK09", s("S2", "vtoroj_den", "dobavit"), ["S2"]), ("AK09", s("S1", "uderzhanie_dnej", 1), ["S1"]),
        ("AK10", s("S1", "filtr_dlinnyh", {"vid": "rynok", "okno": 200}), ["S1"]), ("AK10", s("S2", "filtr_dlinnyh", {"vid": "trend", "okno": 100}), ["S2"]),
        ("AK10", pop("S1", "filtr_dlinnyh"), ["S1"]), ("AK10", s("S2", "maks_signalov", 3), ["S2"]),
        ("AK11", s("S1", "maks_signalov", 5), ["S1"]), ("AK11", s("S2", "maks_signalov", 7), ["S2"]), ("AK11", s("S1", "filtr_dlinnyh", {"vid": "trend", "okno": 200}), ["S1"]),
        ("AK12", s("S1", "maks_signalov", 3), ["S1"]), ("AK12", s("S2", "maks_signalov", 5), ["S2"]),
        ("AK12", s("S1", "porog_storon", {"dlinnye": 2.0, "korotkie": 2.5}), ["S1"]), ("AK12", s("S2", "porog", 1.5), ["S2"]),
        ("AK12", pop("S1", "ili"), ["S1"]), ("AK12", s("S2", "cel", 1.0), ["S2"]), ("AK12", s("S2", "vyhod_vremya", "12:00"), ["S2"]),
        ("AK06", napr("S1", "dlinnye"), ["S1"]), ("AK06", napr("S2", "korotkie"), ["S2"]),
        ("AK06", top("den", "fajl"), ["den"]), ("AK06", top("dividendy", False), ["dividendy"]),
        ("AK01", top("semejstvo", "razryv_ves_po_sile"), ["semejstvo"]), ("AK03", top("semejstvo", "razryv_storon_ves"), ["semejstvo"]),
        ("AK08", top("semejstvo", "razryv_uderzhanie"), ["semejstvo"]), ("AK09", top("ogovorka", OGOV["uder"]), ["ogovorka"]),
        ("AK01", top("id", "AK02"), ["id"]), ("AK01", top("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    assert sverit("AK01", zag("AK02"), rows) != [] and sverit("AK06", zag("AK07"), rows) != []
    assert sverit("AK08", zag("AK09"), rows) != [] and sverit("AK03", zag("AK04"), rows) != []
