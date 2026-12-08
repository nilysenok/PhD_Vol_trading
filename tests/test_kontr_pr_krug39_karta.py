"""K15-39, круг 39: 9 карточек `varianty/AQ01.json … AQ09.json` равны таблицам `KARTOCHKA_39.md`; все 9 читаются загрузчиком движка
(K56: `ves.na_den`, `razryv_otkr.cel2`, `ves.posle`; K55: `zapas_do_celi`; K48: `zapret_korotkih`, `porog_storon`; K43: `ili`);
база = AP07 (AJ03 + `zapret_korotkih` + `zapas_do_celi` 0,3), вес AQ01 — как AL01; новое поле — у обеих стратегий одинаково; хэши различны; толкования Р404… записаны.
Ожидание строится из текста карточки (разбор четырёх таблиц), не из JSON кругов; AP07 / AL01 берутся из файлов только в тестах «база».
Счёта нет: только `variant.zagruzit`, `variant.hesh`. Мутанты: подмена поля, значения, стратегии, семейства — ловятся."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_39.md"
VAR = DOC / "varianty"
IDS = [f"AQ{i:02d}" for i in range(1, 10)]
SEM = {"ves": "razryv_zapas_ves", "bd": "razryv_byudzhet_dnya", "c2": "razryv_cel2", "po": "razryv_ves_posle"}
OGOV = {"ves": "вариант веса при запасе до цели: см. оговорку KARTOCHKA_39",
        "bd": "вариант бюджета дня: см. оговорку KARTOCHKA_39",
        "c2": "вариант выхода в два приёма: см. оговорку KARTOCHKA_39",
        "po": "вариант веса после исхода: см. оговорку KARTOCHKA_39"}
SLUZH = {"id", "opisanie", "semejstvo", "ogovorka"}
SEMID = ["ves"] + ["bd"] * 2 + ["c2"] * 3 + ["po"] * 3


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", "."))


def para(s):
    a, b = s.split("/")
    return [chislo(a), chislo(b)]


def strok(blk):
    return [kletki(ln) for ln in blk.split("\n") if re.match(r"^\| AQ\d\d \|", ln)]


def tablicy():
    """{id: dict(sem, ...)} — из четырёх таблиц карточки; значения — пары [S1, S2], где они различаются."""
    t = KARTA.read_text(encoding="utf-8")
    a = t.split("### Вес (семейство")[1].split("### Бюджет дня")[0]
    b = t.split("### Бюджет дня (семейство")[1].split("### Выход в два приёма")[0]
    c = t.split("### Выход в два приёма (семейство")[1].split("### Вес после исхода")[0]
    d = t.split("### Вес после исхода (семейство")[1].split("\nФайлы —")[0]
    r = {}
    for k in strok(a):
        m = re.match(r"^`mnozhitel` ([\d,]+ / [\d,]+)$", k[1])
        assert m and len(k) == 2, k
        r[k[0]] = dict(sem="ves", mn=para(m.group(1)))
    for k in strok(b):
        assert len(k) == 3, k
        r[k[0]] = dict(sem="bd", byudzhet=para(k[1]), predel=para(k[2]))
    for k in strok(c):
        m = re.match(r"^доля ([\d,]+), цель ([\d,]+)$", k[2])
        assert m and len(k) == 3, k
        r[k[0]] = dict(sem="c2", cel=chislo(k[1]), dolya=chislo(m.group(1)), x=chislo(m.group(2)))
    for k in strok(d):
        m = re.match(r"^`(ubytok|pribyl)`, (\d+) д(?:ень|ня), ([\d,]+)$", k[1])
        assert m and len(k) == 2, k
        r[k[0]] = dict(sem="po", ishod=m.group(1), dnej=int(m.group(2)), koef=chislo(m.group(3)))
    return r


def zag(hid):
    return json.loads((VAR / f"{hid}.json").read_text(encoding="utf-8"))


def ozhidanie(row, sid, mn):
    """Набор правил S1 / S2: база AP07 плюс вес AQ01 (`mn` — из строки AQ01 таблицы карточки) плюс названное в строке — у обеих стратегий."""
    i = 0 if sid == "S1" else 1
    ro = {"sila": "z" if sid == "S1" else "polosa_doh", "okno": 20, "porog": 2.0, "maks": None, "stop": None, "cel": 0.5,
          "vyhod_vremya": None, "maks_signalov": 5, "otnositelno_indeksa": None, "otn_10": None}
    if sid == "S1":
        ro["ili"] = {"sila": "polosa_doh", "okno": 20, "porog": 2.0}
    ro["porog_storon"] = {"dlinnye": 2.5, "korotkie": 2.0}
    ro["zapret_korotkih"] = True
    ro["zapas_do_celi"] = 0.3
    ves = {"mnozhitel": mn[i]}
    sem = row["sem"]
    if sem == "bd":
        ves = {"na_den": {"byudzhet": row["byudzhet"][i], "predel": row["predel"][i]}}
    elif sem == "c2":
        ro["cel"] = row["cel"]
        ro["cel2"] = {"dolya": row["dolya"], "cel": row["x"]}
    elif sem == "po":
        ves["posle"] = {"ishod": row["ishod"], "dnej": row["dnej"], "koef": row["koef"]}
    return {"tf_signala": "10m", "tf_vhoda": "10m", "sessii": "osnovnaya", "napravleniya": "obe", "razryv_otkr": ro, "ves": ves,
            "trend": {"rezhim": "net"}, "vyhod": {"srednyaya": {"tip": "net"}, "atr_okno": 14, "pauza": 0},
            "parametry": {"rezhim": "postoyannye"}}


def sverit(hid, j, rows):
    """Список расхождений карточки j (dict) с ожиданием из таблицы карточки. Пусто — равна."""
    row, bad = rows[hid], []
    sem = row["sem"]
    mn = rows["AQ01"]["mn"]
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
        if j.get(sid) != ozhidanie(row, sid, mn):
            bad.append(sid)
    if set(j) - SLUZH - {"dividendy", "den", "S1", "S2"}:
        bad.append("lishnee")
    return bad


def pozdnie_varianty():
    """Варианты кругов после 39-го — по спискам KARTOCHKA_N.json с N > 39."""
    return {h for f in VAR.glob("KARTOCHKA_*.json") if int(f.stem.split("_")[1]) > 39
            for h in json.loads(f.read_text(encoding="utf-8"))["varianty"]}


def test_tablicy_9_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = KARTA.read_text(encoding="utf-8")
    assert "Попытки № 1167–1184 (9 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 1167" in t and '"bez_luchshih_dnej": 3' in t
    assert [rows[h]["sem"] for h in IDS] == SEMID
    assert rows["AQ01"]["mn"] == [2.5, 2.1]
    assert (rows["AQ02"]["byudzhet"], rows["AQ02"]["predel"]) == ([7.5, 6.3], [3.75, 3.15])
    assert (rows["AQ03"]["byudzhet"], rows["AQ03"]["predel"]) == ([5.0, 4.2], [5.0, 4.2])
    assert [(rows[h]["cel"], rows[h]["dolya"], rows[h]["x"]) for h in ("AQ04", "AQ05", "AQ06")] == [(0.5, 0.5, 1.0), (0.5, 0.5, 0.75), (0.25, 0.5, 0.5)]
    assert [(rows[h]["ishod"], rows[h]["dnej"], rows[h]["koef"]) for h in ("AQ07", "AQ08", "AQ09")] == [("ubytok", 1, 0.5), ("ubytok", 2, 0.5), ("pribyl", 1, 0.5)]
    assert all(f"`{s}`" in t for s in SEM.values()) or "razryv_cel2" in t


@pytest.mark.parametrize("hid", IDS)
def test_aq_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS)
def test_baza_ap07_i_ves_al01(hid):
    j, ap07, al01 = zag(hid), zag("AP07"), zag("AL01")
    assert set(j) == set(ap07) and all(j[k] == ap07[k] for k in set(ap07) - SLUZH - {"S1", "S2"})
    for sid in ("S1", "S2"):
        ro = j[sid]["razryv_otkr"]
        assert ro["maks_signalov"] == 5 and ro["zapret_korotkih"] is True and ro["zapas_do_celi"] == 0.3
        assert ro["porog_storon"] == {"dlinnye": 2.5, "korotkie": 2.0}
        base = {k: v for k, v in ro.items() if k not in ("cel2", "cel")}
        assert base == {k: v for k, v in ap07[sid]["razryv_otkr"].items() if k != "cel"}
        if hid == "AQ01":  # вес AQ01 — как AL01; остальное — как AP07
            assert j[sid]["ves"] == al01[sid]["ves"]
            assert {k: v for k, v in j[sid].items() if k != "ves"} == ap07[sid]


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True and v.S1.sessii == v.S2.sessii == "osnovnaya"
    row = tablicy()[hid]
    for i, s in enumerate((v.S1, v.S2)):
        ro = s.razryv_otkr
        assert ro.zapret_korotkih is not None and ro.porog_storon is not None and ro.zapas_do_celi == 0.3 and ro.maks_signalov == 5
        if row["sem"] == "bd":
            assert s.ves.na_den.byudzhet == row["byudzhet"][i] and s.ves.na_den.predel == row["predel"][i]
            assert s.ves.posle is None and ro.cel2 is None
        elif row["sem"] == "c2":
            assert ro.cel == row["cel"] and (ro.cel2.dolya, ro.cel2.cel) == (row["dolya"], row["x"])
            assert s.ves.na_den is None and s.ves.posle is None
        elif row["sem"] == "po":
            assert (s.ves.posle.ishod, s.ves.posle.dnej, s.ves.posle.koef) == (row["ishod"], row["dnej"], row["koef"])
            assert s.ves.na_den is None and ro.cel2 is None and ro.cel == 0.5
        else:
            assert s.ves.na_den is None and s.ves.posle is None and ro.cel2 is None
        if row["sem"] != "bd":
            assert s.ves.mnozhitel == tablicy()["AQ01"]["mn"][i]


def test_heshi_9_razlichny_i_otlichny_ot_baz():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 9, sorted(h.items())
    for baza in ("AJ03", "AK01", "AK12", "AL01", "AL06", "AM01", "AN04", "AO01", "AP01", "AP07"):
        assert variant.hesh(variant.zagruzit(VAR / f"{baza}.json")) not in h.values()


def test_spisok_i_klyuchi_kartochki_kruga_39():
    k = json.loads((VAR / "KARTOCHKA_39.json").read_text(encoding="utf-8"))
    assert k == {"karta": 39, "varianty": IDS, "popytka_nachalo": 1167, "opredelenie": "s_dividendami", "shkala": "kalendarnaya",
                 "bez_luchshih_dnej": 3}
    assert sorted(p.stem for p in VAR.glob("AQ[0-9][0-9].json")) == IDS
    assert not (set(IDS) & pozdnie_varianty())


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_39_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(404, 404 + len(nomera))) and len(nomera) >= 7
    for tema in ("na_den", "cel2", "posle", "zapas_do_celi", "zapret_korotkih", "porog_storon", "обеих стратегий", "mnozhitel",
                 "`razryv_zapas_ves`", "`razryv_byudzhet_dnya`", "`razryv_cel2`", "`razryv_ves_posle`", "`razryv_otkr`", "Р1–Р403",
                 "1167", "K56", "AP07", "AL01", "AJ03", "bez_luchshih_dnej", "12,5", "2,5", "2,0"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    ro = lambda sid, k, v: (lambda m: m[sid]["razryv_otkr"].__setitem__(k, v))
    ves = lambda sid, v: (lambda m: m[sid].__setitem__("ves", v))
    top = lambda k, v: (lambda m: m.__setitem__(k, v))
    pop = lambda sid, k: (lambda m: m[sid]["razryv_otkr"].pop(k))
    cases = [
        ("AQ01", ves("S1", {"mnozhitel": 2.1}), ["S1"]), ("AQ01", ves("S2", {"mnozhitel": 2.5}), ["S2"]),
        ("AQ01", ro("S1", "zapas_do_celi", 0.5), ["S1"]), ("AQ01", pop("S2", "zapas_do_celi"), ["S2"]),
        ("AQ01", ro("S1", "cel2", {"dolya": 0.5, "cel": 1.0}), ["S1"]),
        ("AQ02", ves("S1", {"na_den": {"byudzhet": 6.3, "predel": 3.75}}), ["S1"]),
        ("AQ02", ves("S2", {"na_den": {"byudzhet": 6.3, "predel": 3.75}}), ["S2"]),
        ("AQ02", ves("S1", {"na_den": {"byudzhet": 7.5, "predel": 3.75}, "mnozhitel": 2.5}), ["S1"]),
        ("AQ03", ves("S2", {"na_den": {"byudzhet": 4.2, "predel": 3.15}}), ["S2"]),
        ("AQ03", ves("S1", {"mnozhitel": 2.5}), ["S1"]),
        ("AQ04", ro("S1", "cel2", {"dolya": 0.5, "cel": 0.75}), ["S1"]), ("AQ04", ro("S2", "cel2", {"dolya": 0.33, "cel": 1.0}), ["S2"]),
        ("AQ04", pop("S2", "cel2"), ["S2"]), ("AQ04", ro("S1", "cel", 0.25), ["S1"]),
        ("AQ05", ro("S2", "cel2", {"dolya": 0.5, "cel": 1.0}), ["S2"]), ("AQ05", ro("S1", "cel2", {"dolya": 0.5, "cel": 0.75, "x": 1}), ["S1"]),
        ("AQ06", ro("S1", "cel", 0.5), ["S1"]), ("AQ06", ro("S2", "cel2", {"dolya": 0.5, "cel": 0.75}), ["S2"]),
        ("AQ07", ves("S1", {"mnozhitel": 2.5, "posle": {"ishod": "pribyl", "dnej": 1, "koef": 0.5}}), ["S1"]),
        ("AQ07", ves("S2", {"mnozhitel": 2.1, "posle": {"ishod": "ubytok", "dnej": 2, "koef": 0.5}}), ["S2"]),
        ("AQ08", ves("S1", {"mnozhitel": 2.5, "posle": {"ishod": "ubytok", "dnej": 2, "koef": 0.25}}), ["S1"]),
        ("AQ08", ves("S2", {"mnozhitel": 2.1}), ["S2"]),
        ("AQ09", ves("S2", {"mnozhitel": 2.1, "posle": {"ishod": "ubytok", "dnej": 1, "koef": 0.5}}), ["S2"]),
        ("AQ09", ro("S1", "ili", None), ["S1"]), ("AQ09", ro("S2", "zapret_korotkih", False), ["S2"]),
        ("AQ09", ro("S1", "porog_storon", {"dlinnye": 2.0, "korotkie": 2.0}), ["S1"]), ("AQ08", ro("S2", "maks_signalov", 7), ["S2"]),
        ("AQ07", lambda m: m["S1"].__setitem__("napravleniya", "dlinnye"), ["S1"]),
        ("AQ06", top("den", "fajl"), ["den"]), ("AQ06", top("dividendy", False), ["dividendy"]),
        ("AQ01", top("semejstvo", "razryv_cel2"), ["semejstvo"]), ("AQ04", top("semejstvo", "razryv_zapas_ves"), ["semejstvo"]),
        ("AQ07", top("ogovorka", OGOV["bd"]), ["ogovorka"]), ("AQ01", top("id", "AQ02"), ["id"]),
        ("AQ01", top("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    for a, b in (("AQ01", "AQ07"), ("AQ02", "AQ03"), ("AQ04", "AQ05"), ("AQ07", "AQ08"), ("AQ08", "AQ09"), ("AQ03", "AQ06")):
        assert sverit(a, zag(b), rows) != []
