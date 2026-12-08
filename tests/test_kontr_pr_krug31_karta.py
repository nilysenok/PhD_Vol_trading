"""K15-31, круг 31: 12 карточек `varianty/AI01.json … AI12.json` равны таблицам `KARTOCHKA_31.md`; все 12 читаются загрузчиком движка
(K47: `limit`, `pereryv`, `bez_otsechki`, `korotkie`; K39: `ves`; K43: `ili`); S1 базы тождественна S1 AH09, S2 — S2 AF05 там, где
карточка их не меняет; хэши различны; толкования Р341… записаны.
Ожидание строится из текста карточки (разбор четырёх таблиц), не из JSON кругов; AH09 / AF05 берутся из файлов только в тестах «отличается от».
Счёта нет: только `variant.zagruzit`, `variant.hesh`. Мутанты: подмена поля, значения, стратегии, семейства — ловятся."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_31.md"
VAR = DOC / "varianty"
IDS = [f"AI{i:02d}" for i in range(1, 13)]
SEM = {"ves": "razryv_otkr_ves", "limit": "razryv_limit", "storona": "razryv_storona", "kalendar": "razryv_kalendar"}
OGOV = {"ves": "вариант одиночного разрыва с весом: см. оговорку KARTOCHKA_31",
        "limit": "вариант лимитного входа при разрыве: см. оговорку KARTOCHKA_31",
        "storona": "вариант стороны сделки при разрыве: см. оговорку KARTOCHKA_31",
        "kalendar": "вариант календарного отбора при разрыве: см. оговорку KARTOCHKA_31"}
SLUZH = {"id", "opisanie", "semejstvo", "ogovorka"}
NOVYE = ("limit", "pereryv", "bez_otsechki")
NAPR = {"длинные": "dlinnye", "короткие": "korotkie"}


def tekst():
    return KARTA.read_text(encoding="utf-8")


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", "."))


def kalendar_pole(s):
    r = {}
    m = re.search(r"`pereryv` = `(bez|tolko)`", s)
    if m:
        r["pereryv"] = m.group(1)
    if "`bez_otsechki`" in s:
        r["bez_otsechki"] = True
    assert r, s
    return r


def tablicy():
    """{id: dict(sem, ...)} — из четырёх таблиц карточки."""
    t = tekst()
    a = t.split("### Вес (семейство")[1].split("### Лимитный вход")[0]
    b = t.split("### Лимитный вход")[1].split("### Сторона")[0]
    c = t.split("### Сторона")[1].split("### Календарь")[0]
    d = t.split("### Календарь")[1].split("\nФайлы — ")[0]
    r = {}
    for sem, blk, n in (("ves", a, 3), ("limit", b, 3), ("storona", c, 2), ("kalendar", d, 2)):
        for ln in blk.split("\n"):
            if re.match(r"^\| AI\d\d \|", ln):
                k = kletki(ln)
                assert len(k) == n and k[0] not in r, ln
                if sem == "ves":
                    r[k[0]] = dict(sem=sem, v1=chislo(k[1]), v2=chislo(k[2]))
                elif sem == "limit":
                    srok = None if "до конца дня" in k[2] else int(k[2])
                    r[k[0]] = dict(sem=sem, limit={"dolya": chislo(k[1]), "srok": srok})
                elif sem == "storona":
                    r[k[0]] = dict(sem=sem, napr=NAPR[k[1]])
                else:
                    r[k[0]] = dict(sem=sem, pole=kalendar_pole(k[1]))
    return r


def zag(hid, papka=VAR):
    return json.loads((papka / f"{hid}.json").read_text(encoding="utf-8"))


def ozhidanie(row, sid):
    """Набор правил S1 (как AH09) или S2 (как AF05) по строке таблицы карточки и общим условиям."""
    ro = {"sila": "z" if sid == "S1" else "polosa_doh", "okno": 20, "porog": 2.0, "maks": None, "stop": None, "cel": 0.5,
          "vyhod_vremya": None, "maks_signalov": 5, "otnositelno_indeksa": None, "otn_10": None}
    if sid == "S1":
        ro["ili"] = {"sila": "polosa_doh", "okno": 20, "porog": 2.0}
    m = {"tf_signala": "10m", "tf_vhoda": "10m", "sessii": "osnovnaya", "napravleniya": "obe", "razryv_otkr": ro,
         "trend": {"rezhim": "net"}, "vyhod": {"srednyaya": {"tip": "net"}, "atr_okno": 14, "pauza": 0},
         "parametry": {"rezhim": "postoyannye"}}
    sem = row["sem"]
    if sem == "ves":
        m["ves"] = {"mnozhitel": row["v1"] if sid == "S1" else row["v2"]}
    elif sem == "limit":
        ro["limit"] = copy.deepcopy(row["limit"])
    elif sem == "storona":
        m["napravleniya"] = row["napr"]
    else:
        ro.update(row["pole"])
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
    """Варианты кругов после 31-го — по спискам KARTOCHKA_N.json с N > 31."""
    return {h for f in VAR.glob("KARTOCHKA_*.json") if int(f.stem.split("_")[1]) > 31
            for h in json.loads(f.read_text(encoding="utf-8"))["varianty"]}


def test_tablicy_12_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = tekst()
    assert "Попытки № 993–1016 (12 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 993" in t and '"bez_luchshih_dnej": 3' in t
    assert [rows[h]["sem"] for h in IDS] == ["ves"] * 2 + ["limit"] * 4 + ["storona"] * 2 + ["kalendar"] * 4
    assert [(rows[h]["v1"], rows[h]["v2"]) for h in IDS[:2]] == [(1.7, 1.6), (2.0, 1.6)]
    assert [rows[h]["limit"] for h in IDS[2:6]] == [{"dolya": 0.25, "srok": None}, {"dolya": 0.5, "srok": None},
                                                    {"dolya": 0.25, "srok": 6}, {"dolya": 0.1, "srok": 6}]
    assert [rows[h]["napr"] for h in IDS[6:8]] == ["dlinnye", "korotkie"]
    assert [rows[h]["pole"] for h in IDS[8:]] == [{"pereryv": "bez"}, {"pereryv": "tolko"}, {"bez_otsechki": True},
                                                  {"pereryv": "bez", "bez_otsechki": True}]
    assert all(f"`{s}`" in t for s in SEM.values())


@pytest.mark.parametrize("hid", IDS)
def test_ai_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


def bez_izmenenij(s):
    s = copy.deepcopy(s)
    for k in NOVYE:
        s["razryv_otkr"].pop(k, None)
    s.pop("ves", None)
    s["napravleniya"] = "obe"
    return s


@pytest.mark.parametrize("hid", IDS)
def test_baza_s1_ah09_s2_af05_i_izmenenie_tolko_nazvannoe(hid):
    j, ah, af = zag(hid), zag("AH09"), zag("AF05")
    assert set(j) == set(af) and all(j[k] == af[k] for k in set(af) - SLUZH - {"S1", "S2"})
    assert bez_izmenenij(j["S1"]) == ah["S1"]                    # S1 базы = S1 AH09 (при названных изменениях — без них)
    assert bez_izmenenij(j["S2"]) == af["S2"]                    # S2 базы = S2 AF05
    row = tablicy()[hid]
    if row["sem"] == "ves":
        assert (j["S1"]["ves"], j["S2"]["ves"]) == ({"mnozhitel": row["v1"]}, {"mnozhitel": row["v2"]})
    for sid in ("S1", "S2"):
        ro = j[sid]["razryv_otkr"]
        if row["sem"] != "ves":
            assert "ves" not in j[sid]                          # вес — только у AI01, AI02
        if row["sem"] == "limit":
            assert ro["limit"] == row["limit"] and not {"pereryv", "bez_otsechki"} & set(ro)
        elif row["sem"] == "kalendar":
            assert {k: ro[k] for k in ("pereryv", "bez_otsechki") if k in ro} == row["pole"] and "limit" not in ro
        else:
            assert not set(NOVYE) & set(ro)
        assert j[sid]["napravleniya"] == (row["napr"] if row["sem"] == "storona" else "obe")
    if row["sem"] in ("limit", "storona", "kalendar"):           # S1 / S2 без изменений тождественны базам
        assert (j["S1"] == ah["S1"]) is False and (j["S2"] == af["S2"]) is False


def test_ai01_ai02_s2_otlichayutsya_ot_af05_tolko_vesom_a_s1_ot_ah09():
    for hid in IDS[:2]:
        j, ah, af = zag(hid), zag("AH09"), zag("AF05")
        assert set(j["S1"]) - set(ah["S1"]) == {"ves"} and set(j["S2"]) - set(af["S2"]) == {"ves"}
        assert j["S1"]["razryv_otkr"] == ah["S1"]["razryv_otkr"] and j["S2"]["razryv_otkr"] == af["S2"]["razryv_otkr"]


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True and v.S1.sessii == v.S2.sessii == "osnovnaya"
    assert v.S1.razryv_otkr.sila == "z" and v.S1.razryv_otkr.ili is not None
    assert v.S2.razryv_otkr.sila == "polosa_doh" and v.S2.razryv_otkr.ili is None
    i = IDS.index(hid)
    assert (v.S1.ves is not None) is (i < 2) and (v.S2.ves is not None) is (i < 2)
    assert (v.S1.razryv_otkr.limit is not None) is (2 <= i < 6) and (v.S2.razryv_otkr.limit is not None) is (2 <= i < 6)
    assert v.S1.napravleniya == v.S2.napravleniya == {6: "dlinnye", 7: "korotkie"}.get(i, "obe")
    assert (v.S1.razryv_otkr.bez_otsechki is not None) is (i in (10, 11))
    assert (v.S2.razryv_otkr.pereryv is not None) is (i in (8, 9, 11))


def test_heshi_12_razlichny_i_otlichny_ot_baz():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 12, sorted(h.items())
    for baza in ("AH09", "AF05"):
        assert variant.hesh(variant.zagruzit(VAR / f"{baza}.json")) not in h.values()


def test_spisok_i_klyuchi_kartochki_kruga_31():
    k = json.loads((VAR / "KARTOCHKA_31.json").read_text(encoding="utf-8"))
    assert k == {"karta": 31, "varianty": IDS, "popytka_nachalo": 993, "opredelenie": "s_dividendami", "shkala": "kalendarnaya",
                 "bez_luchshih_dnej": 3}
    assert sorted(p.stem for p in VAR.glob("AI[0-9][0-9].json")) == IDS
    assert not (set(IDS) & pozdnie_varianty())


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_31_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(341, 341 + len(nomera))) and len(nomera) >= 8
    for tema in ("limit", "pereryv", "bez_otsechki", "korotkie", "обеих стратегий", "`razryv_otkr_ves`", "`razryv_limit`",
                 "`razryv_storona`", "`razryv_kalendar`", "`razryv_otkr`", "Р1–Р340", "993", "K47", "AH09", "AF05",
                 "bez_luchshih_dnej", "srok = null", "ves", "ili"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    s = lambda sid, k, v: (lambda m: m[sid]["razryv_otkr"].__setitem__(k, v))
    top = lambda k, v: (lambda m: m.__setitem__(k, v))
    ves = lambda sid, v: (lambda m: m[sid].__setitem__("ves", {"mnozhitel": v}))
    napr = lambda sid, v: (lambda m: m[sid].__setitem__("napravleniya", v))
    pop = lambda sid, k: (lambda m: m[sid]["razryv_otkr"].pop(k))
    cases = [
        ("AI01", ves("S1", 2.0), ["S1"]), ("AI01", ves("S2", 1.7), ["S2"]), ("AI02", ves("S2", 2.0), ["S2"]),
        ("AI02", ves("S1", 3.4), ["S1"]), ("AI01", lambda m: m["S1"].pop("ves"), ["S1"]), ("AI02", lambda m: m["S2"].pop("ves"), ["S2"]),
        ("AI03", ves("S1", 1.7), ["S1"]), ("AI01", s("S1", "ili", None), ["S1"]), ("AI02", pop("S1", "ili"), ["S1"]),
        ("AI03", s("S1", "limit", {"dolya": 0.5, "srok": None}), ["S1"]), ("AI03", s("S2", "limit", {"dolya": 0.25, "srok": 6}), ["S2"]),
        ("AI04", s("S2", "limit", {"dolya": 0.25, "srok": None}), ["S2"]), ("AI04", pop("S1", "limit"), ["S1"]),
        ("AI05", s("S1", "limit", {"dolya": 0.25, "srok": None}), ["S1"]), ("AI05", s("S2", "limit", {"dolya": 0.25, "srok": 3}), ["S2"]),
        ("AI06", s("S1", "limit", {"dolya": 0.25, "srok": 6}), ["S1"]), ("AI06", s("S2", "limit", {"dolya": 0.1, "srok": 12}), ["S2"]),
        ("AI06", s("S1", "pereryv", "bez"), ["S1"]),
        ("AI07", napr("S1", "korotkie"), ["S1"]), ("AI07", napr("S2", "obe"), ["S2"]), ("AI08", napr("S2", "dlinnye"), ["S2"]),
        ("AI08", napr("S1", "obe"), ["S1"]), ("AI07", s("S1", "limit", {"dolya": 0.25, "srok": None}), ["S1"]),
        ("AI09", s("S1", "pereryv", "tolko"), ["S1"]), ("AI09", pop("S2", "pereryv"), ["S2"]), ("AI10", s("S2", "pereryv", "bez"), ["S2"]),
        ("AI10", s("S1", "bez_otsechki", True), ["S1"]), ("AI11", s("S1", "bez_otsechki", False), ["S1"]),
        ("AI11", pop("S2", "bez_otsechki"), ["S2"]), ("AI11", s("S2", "pereryv", "bez"), ["S2"]),
        ("AI12", pop("S1", "pereryv"), ["S1"]), ("AI12", pop("S2", "bez_otsechki"), ["S2"]), ("AI12", s("S1", "pereryv", "tolko"), ["S1"]),
        ("AI09", s("S2", "bez_otsechki", True), ["S2"]),
        ("AI05", s("S1", "sila", "polosa_doh"), ["S1"]), ("AI05", s("S2", "sila", "z"), ["S2"]),
        ("AI05", s("S2", "okno", 60), ["S2"]), ("AI05", s("S1", "porog", 2.5), ["S1"]), ("AI05", s("S2", "cel", 1.0), ["S2"]),
        ("AI05", s("S1", "maks_signalov", 3), ["S1"]), ("AI05", s("S2", "vyhod_vremya", "12:00"), ["S2"]),
        ("AI05", s("S2", "podtverzhdenie", True), ["S2"]),
        ("AI05", s("S1", "ili", {"sila": "polosa_doh", "okno": 10, "porog": 2.0}), ["S1"]),
        ("AI05", s("S2", "ili", {"sila": "polosa_doh", "okno": 10, "porog": 2.0}), ["S2"]),
        ("AI05", top("den", "fajl"), ["den"]), ("AI05", top("dividendy", False), ["dividendy"]),
        ("AI01", top("semejstvo", "razryv_limit"), ["semejstvo"]), ("AI03", top("semejstvo", "razryv_kalendar"), ["semejstvo"]),
        ("AI07", top("semejstvo", "razryv_otkr_ves"), ["semejstvo"]), ("AI09", top("ogovorka", OGOV["limit"]), ["ogovorka"]),
        ("AI01", top("id", "AI02"), ["id"]), ("AI01", top("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    assert sverit("AI01", zag("AI02"), rows) != [] and sverit("AI07", zag("AI08"), rows) != []
