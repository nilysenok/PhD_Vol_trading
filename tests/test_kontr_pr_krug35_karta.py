"""K15-35, круг 35: 11 карточек `varianty/AM01.json … AM11.json` равны таблицам `KARTOCHKA_35.md`; все 11 читаются загрузчиком движка
(K51: `ves.storony`, `cel_posle`, `oborot_rang`, `mediana_maks`; K48: `zapret_korotkih`, `porog_storon`; K43: `ili`);
база = AJ03 плюс `zapret_korotkih` (= AK12 с `maks_signalov` 5 = AL06 с `maks_signalov` 5), отличие — только названное; хэши различны; толкования Р374… записаны.
Ожидание строится из текста карточки (разбор четырёх таблиц), не из JSON кругов; AK12 / AL06 берутся из файлов только в тесте «база».
Счёта нет: только `variant.zagruzit`, `variant.hesh`. Мутанты: подмена поля, значения, стратегии, семейства — ловятся."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_35.md"
VAR = DOC / "varianty"
IDS = [f"AM{i:02d}" for i in range(1, 12)]
SEM = {"ves": "razryv_ves_storon", "cel": "razryv_cel_posle", "obor": "razryv_oborot_rang", "med": "razryv_mediana"}
OGOV = {"ves": "вариант размера по сторонам: см. оговорку KARTOCHKA_35",
        "cel": "вариант цели, сближающейся со временем: см. оговорку KARTOCHKA_35",
        "obor": "вариант отбора по обороту: см. оговорку KARTOCHKA_35",
        "med": "вариант фильтра общего разрыва рынка: см. оговорку KARTOCHKA_35"}
SLUZH = {"id", "opisanie", "semejstvo", "ogovorka"}
NOVYE = ("cel_posle", "oborot_rang", "mediana_maks")


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", "."))


def strok(blk, n):
    out = []
    for ln in blk.split("\n"):
        if re.match(r"^\| AM\d\d \|", ln):
            k = kletki(ln)
            assert len(k) == n, ln
            out.append(k)
    return out


def tablicy():
    """{id: dict(sem, ...)} — из четырёх таблиц карточки."""
    t = KARTA.read_text(encoding="utf-8")
    a = t.split("### Размер по сторонам (семейство")[1].split("### Цель, сближающаяся со временем")[0]
    b = t.split("### Цель, сближающаяся со временем")[1].split("### Отбор по обороту")[0]
    c = t.split("### Отбор по обороту")[1].split("### Фильтр общего разрыва")[0]
    d = t.split("### Фильтр общего разрыва")[1].split("\nФайлы — ")[0]
    r = {}
    for k in strok(a, 3):
        r[k[0]] = dict(sem="ves", dl=chislo(k[1]), ko=chislo(k[2]))
    for k in strok(b, 3):
        assert re.match(r"^\d\d:\d\d$", k[1]), k
        r[k[0]] = dict(sem="cel", vremya=k[1], cel=chislo(k[2]))
    for k in strok(c, 2):
        m = re.match(r"^`(luchshie|hudshie)` (\d+)$", k[1])
        assert m, k
        r[k[0]] = dict(sem="obor", kto=m.group(1), n=int(m.group(2)))
    for k in strok(d, 2):
        r[k[0]] = dict(sem="med", k=chislo(k[1]))
    return r


def zag(hid, papka=VAR):
    return json.loads((papka / f"{hid}.json").read_text(encoding="utf-8"))


def ozhidanie(row, sid):
    """Набор правил S1 / S2: база (AJ03 плюс `zapret_korotkih`) плюс названное в строке таблицы карточки."""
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
        m["ves"] = {"storony": {"dlinnye": row["dl"], "korotkie": row["ko"]}}
    elif sem == "cel":
        ro["cel_posle"] = {"vremya": row["vremya"], "cel": row["cel"]}
    elif sem == "obor":
        ro["oborot_rang"] = {"okno": 60, row["kto"]: row["n"]}
    else:
        ro["mediana_maks"] = row["k"]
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
    """Варианты кругов после 35-го — по спискам KARTOCHKA_N.json с N > 35."""
    return {h for f in VAR.glob("KARTOCHKA_*.json") if int(f.stem.split("_")[1]) > 35
            for h in json.loads(f.read_text(encoding="utf-8"))["varianty"]}


def bez_novyh(s):
    s = copy.deepcopy(s)
    for k in NOVYE + ("maks_signalov_storony", "cel_storon", "povtor", "vtoroj_den"):
        s["razryv_otkr"].pop(k, None)
    s["razryv_otkr"]["maks_signalov"] = 5
    s.pop("ves", None)
    return s


def test_tablicy_11_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = KARTA.read_text(encoding="utf-8")
    assert "Попытки № 1087–1108 (11 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 1087" in t and '"bez_luchshih_dnej": 3' in t
    assert [rows[h]["sem"] for h in IDS] == ["ves"] * 3 + ["cel"] * 3 + ["obor"] * 3 + ["med"] * 2
    assert [(rows[h]["dl"], rows[h]["ko"]) for h in IDS[:3]] == [(0.75, 1.25), (0.5, 1.5), (0.25, 1.75)]
    assert [(rows[h]["vremya"], rows[h]["cel"]) for h in IDS[3:6]] == [("12:00", 0.25), ("14:00", 0.25), ("16:00", 0.25)]
    assert [(rows[h]["kto"], rows[h]["n"]) for h in IDS[6:9]] == [("luchshie", 12), ("luchshie", 8), ("hudshie", 9)]
    assert [rows[h]["k"] for h in IDS[9:]] == [1.0, 0.5]
    assert all(f"`{s}`" in t for s in SEM.values())


@pytest.mark.parametrize("hid", IDS)
def test_am_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS)
def test_baza_aj03_zapret_i_izmenenie_tolko_nazvannoe(hid):
    j, ak12, al06, aj03 = zag(hid), zag("AK12"), zag("AL06"), zag("AJ03")
    row = tablicy()[hid]
    assert set(j) == set(ak12) and all(j[k] == ak12[k] for k in set(ak12) - SLUZH - {"S1", "S2"})
    for sid in ("S1", "S2"):
        s = bez_novyh(j[sid])
        assert s == bez_novyh(ak12[sid])                                  # = AK12 с maks_signalov 5
        assert s == bez_novyh(al06[sid])                                  # = AL06 с maks_signalov вместо maks_signalov_storony
        ro = j[sid]["razryv_otkr"]
        ro3 = copy.deepcopy(aj03[sid]["razryv_otkr"])
        ro3["zapret_korotkih"] = True
        assert {k: v for k, v in ro.items() if k not in NOVYE} == ro3     # AJ03 плюс zapret_korotkih
        nazv = {"cel": {"cel_posle"}, "obor": {"oborot_rang"}, "med": {"mediana_maks"}}.get(row["sem"], set())
        assert {k for k in NOVYE if k in ro} == nazv
        assert (("ves" in j[sid]) is (row["sem"] == "ves"))             # размер — только AM01–AM03
        assert ro["cel"] == 0.5 and ro["maks_signalov"] == 5


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True and v.S1.sessii == v.S2.sessii == "osnovnaya"
    i = IDS.index(hid)
    assert v.S1.razryv_otkr.sila == "z" and v.S2.razryv_otkr.sila == "polosa_doh"
    assert v.S1.razryv_otkr.ili is not None and v.S2.razryv_otkr.ili is None
    rows = tablicy()[hid]
    for sid in (v.S1, v.S2):
        ro = sid.razryv_otkr
        assert ro.zapret_korotkih is not None and ro.porog_storon is not None
        assert ro.maks_signalov == 5 and ro.cel == 0.5 and ro.maks_signalov_storony is None
        assert (sid.ves is not None) is (i < 3)
        assert (ro.cel_posle is not None) is (3 <= i < 6)
        assert (ro.oborot_rang is not None) is (6 <= i < 9)
        assert (ro.mediana_maks is not None) is (i >= 9)
        assert ro.cel_storon is None and ro.povtor is None and ro.vtoroj_den is None and ro.uderzhanie_dnej is None
        if rows["sem"] == "ves":
            assert (sid.ves.storony.dlinnye, sid.ves.storony.korotkie) == (rows["dl"], rows["ko"])
        if rows["sem"] == "cel":
            assert ro.cel_posle.vremya == rows["vremya"] and ro.cel_posle.cel == rows["cel"]
        if rows["sem"] == "obor":
            assert ro.oborot_rang.okno == 60 and getattr(ro.oborot_rang, rows["kto"]) == rows["n"]
        if rows["sem"] == "med":
            assert ro.mediana_maks == rows["k"]


def test_heshi_11_razlichny_i_otlichny_ot_baz():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 11, sorted(h.items())
    for baza in ("AJ03", "AK01", "AK12", "AL01", "AL06"):
        assert variant.hesh(variant.zagruzit(VAR / f"{baza}.json")) not in h.values()


def test_spisok_i_klyuchi_kartochki_kruga_35():
    k = json.loads((VAR / "KARTOCHKA_35.json").read_text(encoding="utf-8"))
    assert k == {"karta": 35, "varianty": IDS, "popytka_nachalo": 1087, "opredelenie": "s_dividendami", "shkala": "kalendarnaya",
                 "bez_luchshih_dnej": 3}
    assert sorted(p.stem for p in VAR.glob("AM[0-9][0-9].json")) == IDS
    assert not (set(IDS) & pozdnie_varianty())


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_35_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(374, 374 + len(nomera))) and len(nomera) >= 7
    for tema in ("ves.storony", "cel_posle", "oborot_rang", "mediana_maks", "zapret_korotkih", "porog_storon", "обеих стратегий",
                 "`razryv_ves_storon`", "`razryv_cel_posle`", "`razryv_oborot_rang`", "`razryv_mediana`",
                 "`razryv_otkr`", "Р1–Р373", "1087", "K51", "AK12", "AL06", "AJ03", "bez_luchshih_dnej", "porog", "ili"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    s = lambda sid, k, v: (lambda m: m[sid]["razryv_otkr"].__setitem__(k, v))
    top = lambda k, v: (lambda m: m.__setitem__(k, v))
    ves = lambda sid, v: (lambda m: m[sid].__setitem__("ves", v))
    pop = lambda sid, k: (lambda m: m[sid]["razryv_otkr"].pop(k))
    napr = lambda sid, v: (lambda m: m[sid].__setitem__("napravleniya", v))
    cases = [
        ("AM01", ves("S1", {"storony": {"dlinnye": 1.25, "korotkie": 0.75}}), ["S1"]),
        ("AM01", ves("S2", {"storony": {"dlinnye": 0.75, "korotkie": 1.25}, "mnozhitel": 1.0}), ["S2"]),
        ("AM01", lambda m: m["S2"].pop("ves"), ["S2"]), ("AM01", ves("S1", {"mnozhitel": 2.5}), ["S1"]),
        ("AM02", ves("S1", {"storony": {"dlinnye": 0.5, "korotkie": 1.75}}), ["S1"]),
        ("AM02", ves("S2", {"storony": {"dlinnye": 0.25, "korotkie": 1.5}}), ["S2"]),
        ("AM03", ves("S2", {"storony": {"dlinnye": 0.25, "korotkie": 1.5}}), ["S2"]), ("AM03", s("S1", "cel_posle", {"vremya": "12:00", "cel": 0.25}), ["S1"]),
        ("AM04", s("S1", "cel_posle", {"vremya": "14:00", "cel": 0.25}), ["S1"]),
        ("AM04", s("S2", "cel_posle", {"vremya": "12:00", "cel": 0.4}), ["S2"]), ("AM04", pop("S1", "cel_posle"), ["S1"]),
        ("AM05", s("S1", "cel_posle", {"vremya": "12:00", "cel": 0.25}), ["S1"]), ("AM05", s("S2", "cel", 0.75), ["S2"]),
        ("AM06", s("S2", "cel_posle", {"vremya": "16:30", "cel": 0.25}), ["S2"]), ("AM06", pop("S2", "cel_posle"), ["S2"]),
        ("AM06", s("S1", "cel_posle", {"vremya": "16:00", "cel": 0.1}), ["S1"]),
        ("AM07", s("S1", "oborot_rang", {"okno": 60, "luchshie": 8}), ["S1"]),
        ("AM07", s("S2", "oborot_rang", {"okno": 60, "hudshie": 12}), ["S2"]), ("AM07", s("S1", "oborot_rang", {"okno": 20, "luchshie": 12}), ["S1"]),
        ("AM08", s("S2", "oborot_rang", {"okno": 60, "luchshie": 9}), ["S2"]), ("AM08", pop("S1", "oborot_rang"), ["S1"]),
        ("AM08", s("S1", "oborot_rang", {"okno": 60, "hudshie": 8}), ["S1"]),
        ("AM09", s("S1", "oborot_rang", {"okno": 60, "luchshie": 9}), ["S1"]),
        ("AM09", s("S2", "oborot_rang", {"okno": 60, "hudshie": 8}), ["S2"]), ("AM09", s("S2", "maks_signalov", 7), ["S2"]),
        ("AM10", s("S1", "mediana_maks", 0.5), ["S1"]), ("AM10", s("S2", "mediana_maks", 1.5), ["S2"]),
        ("AM10", pop("S2", "mediana_maks"), ["S2"]), ("AM11", s("S2", "mediana_maks", 1.0), ["S2"]),
        ("AM11", s("S1", "mediana_maks", 0.25), ["S1"]), ("AM11", s("S1", "ili", None), ["S1"]),
        ("AM11", s("S2", "vyhod_vremya", "12:00"), ["S2"]), ("AM11", s("S1", "porog", 1.5), ["S1"]),
        ("AM07", s("S2", "zapret_korotkih", False), ["S2"]),
        ("AM06", napr("S1", "dlinnye"), ["S1"]), ("AM10", napr("S2", "korotkie"), ["S2"]),
        ("AM06", top("den", "fajl"), ["den"]), ("AM06", top("dividendy", False), ["dividendy"]),
        ("AM01", top("semejstvo", "razryv_mediana"), ["semejstvo"]), ("AM04", top("semejstvo", "razryv_ves_storon"), ["semejstvo"]),
        ("AM07", top("semejstvo", "razryv_cel_posle"), ["semejstvo"]), ("AM10", top("ogovorka", OGOV["cel"]), ["ogovorka"]),
        ("AM01", top("id", "AM02"), ["id"]), ("AM01", top("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    assert sverit("AM01", zag("AM02"), rows) != [] and sverit("AM04", zag("AM05"), rows) != []
    assert sverit("AM07", zag("AM08"), rows) != [] and sverit("AM10", zag("AM11"), rows) != []
