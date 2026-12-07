"""K15-24a, круг 24: 12 карточек `varianty/AB01.json … AB12.json` равны таблицам и разделам «Общее» `KARTOCHKA_24.md`; все 12 читаются
загрузчиком движка (K37: `razryv_otkr.maks_signalov/otnositelno_indeksa`, `vhod_limit`, `dop.sobytie`); варианты «как I06» совпадают с `I06.json`
поле в поле плюс новое поле; список и три ключа карточки круга; толкования Р272… записаны; вариант целиком (пара S1+S2, без id, описания,
семейства, оговорки) не повторяет ни один прежний вариант.
Ожидание строится из текста карточки (разбор трёх таблиц) и файла I06, не из JSON кругов. Счёта нет: только `variant.zagruzit`, `variant.hesh`.
Мутанты: подмена sila, окна, порога, maks_signalov, otnositelno_indeksa, cel, vyhod_vremya, maks, stop, направлений, тренда, рынка, vhod_limit
(x, dnej, место), dop.sobytie (do, posle), выхода-средней, max_bar, vhod, ТФ, сессии, семейства, den, dividendy, лишний ключ — ловятся."""
import copy
import dataclasses
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_24.md"
VAR = DOC / "varianty"
IDS = [f"AB{i:02d}" for i in range(1, 13)]
SEM = {"odin": "razryv_otkr_odin", "limit": "limit", "sobytie": "sobytie"}
OGOV = {"odin": "вариант одиночного разрыва на открытии: см. оговорку KARTOCHKA_24",
        "limit": "дневной вариант лимитного входа: см. оговорку KARTOCHKA_24",
        "sobytie": "дневной вариант событийного фильтра: см. оговорку KARTOCHKA_24"}
SEM_IDS = {"odin": IDS[:4], "limit": IDS[4:8] + ["AB12"], "sobytie": IDS[8:11]}
TREND200 = {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False}


def tekst():
    return KARTA.read_text(encoding="utf-8")


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", "."))


def nul(s):
    return None if s == "нет" else chislo(s)


def tablicy():
    """{id: dict(sem, i06, ...)} — из трёх таблиц карточки (разрыв: 3 колонки; лимит: 4; событие: 4)."""
    t = tekst()
    odin = t.split("### Одиночный разрыв")[1].split("### Лимитный вход")[0]
    lim = t.split("### Лимитный вход")[1].split("### Событийный фильтр")[0]
    sob = t.split("### Событийный фильтр")[1].split("\nФайлы — ")[0]
    r = {}
    for ln in odin.split("\n"):
        if re.match(r"^\| AB\d\d \|", ln):
            c = kletki(ln)
            assert len(c) == 3 and c[0] not in r, ln
            r[c[0]] = dict(sem="odin", ms=None if c[1] == "нет" else int(c[1]), otn=True if c[2] == "да" else None)
    for ln in lim.split("\n"):
        if re.match(r"^\| AB\d\d \|", ln):
            c = kletki(ln)
            assert len(c) == 4 and c[0] not in r, ln
            r[c[0]] = dict(sem="limit", i06=c[1].startswith("как I06"), limit=(chislo(c[2]), int(c[3])), sob=None)
    for ln in sob.split("\n"):
        if re.match(r"^\| AB\d\d \|", ln):
            c = kletki(ln)
            assert len(c) == 4 and c[0] not in r, ln
            m = re.search(r"vhod_limit` \(([\d,]+); (\d+)\)", c[1])
            r[c[0]] = dict(sem="limit" if m else "sobytie", i06=c[1].startswith("как I06"),
                           limit=(chislo(m.group(1)), int(m.group(2))) if m else None, sob=(int(c[2]), int(c[3])))
    return r


def zag(hid, papka=VAR):
    return json.loads((papka / f"{hid}.json").read_text(encoding="utf-8"))


def razryv(s1, row):
    return {"tf_signala": "10m", "tf_vhoda": "10m", "sessii": "osnovnaya", "napravleniya": "obe",
            "razryv_otkr": {"sila": "z" if s1 else "polosa_razryva", "okno": 20 if s1 else 60, "porog": 2.0 if s1 else 4.0, "maks": None,
                            "stop": None, "cel": 0.5, "vyhod_vremya": None, "maks_signalov": row["ms"], "otnositelno_indeksa": row["otn"]},
            "trend": {"rezhim": "net"}, "vyhod": {"srednyaya": {"tip": "net"}, "atr_okno": 14, "pauza": 0},
            "parametry": {"rezhim": "postoyannye"}}


def ozhidanie(row, sid):
    """Набор правил S1 или S2 по строке таблицы карточки, общим условиям раздела и (как I06) файлу I06."""
    s1 = sid == "S1"
    if row["sem"] == "odin":
        return razryv(s1, row)
    if row["i06"]:                                                            # поля I06 — из его файла, не из таблицы
        i = zag("I06")[sid]
        r = {k: copy.deepcopy(i[k]) for k in ("tf_signala", "tf_vhoda", "sessii", "napravleniya", "vhod", "trend", "rynok", "vyhod")}
    else:
        r = {"tf_signala": "1d", "tf_vhoda": "1d", "sessii": "osnovnaya", "napravleniya": "dlinnye",
             "vhod": {"okno": 20, "porog": 2.0, "razvorot": False, "baza": "cena"}, "trend": {"rezhim": "net"},
             "vyhod": {"srednyaya": {"tip": "z", "z": 0.5} if s1 else {"tip": "peresechenie"}, "atr_okno": 14, "pauza": 0, "max_bar": 5}}
    if row["limit"]:
        r["vhod_limit"] = {"x": row["limit"][0], "dnej": row["limit"][1]}
    if row["sob"]:
        r["dop"] = {"sobytie": {"do": row["sob"][0], "posle": row["sob"][1]}}
    r["parametry"] = {"rezhim": "postoyannye"}
    return r


def sverit(hid, j, rows):
    """Список расхождений карточки j (dict) с ожиданием из таблицы карточки. Пусто — равна."""
    row, bad = rows[hid], []
    sem = "limit" if hid == "AB12" else row["sem"]
    if j.get("id") != hid:
        bad.append("id")
    if j.get("semejstvo") != SEM[sem]:
        bad.append("semejstvo")
    if j.get("ogovorka") != OGOV[sem]:
        bad.append("ogovorka")
    op = j.get("opisanie", "")
    if hid not in op or "`den = osnovnaya`" not in op or SEM[sem] not in op or (row.get("i06") and "I06" not in op):
        bad.append("opisanie")
    if j.get("den") != "osnovnaya":
        bad.append("den")
    if j.get("dividendy") is not True:
        bad.append("dividendy")
    for sid in ("S1", "S2"):
        if j.get(sid) != ozhidanie(row, sid):
            bad.append(sid)
    if set(j) - {"id", "opisanie", "semejstvo", "ogovorka", "dividendy", "den", "S1", "S2"}:
        bad.append("lishnee")
    return bad


def pozdnie_varianty():
    """Варианты кругов после 24-го — по спискам KARTOCHKA_N.json с N > 24 (новый круг тест не роняет)."""
    return {h for f in VAR.glob("KARTOCHKA_*.json") if int(f.stem.split("_")[1]) > 24
            for h in json.loads(f.read_text(encoding="utf-8"))["varianty"]}


def prezhnie_json():
    pozdnie = pozdnie_varianty()
    return [p for p in VAR.glob("*.json") if not p.stem.startswith("KARTOCHKA") and p.stem not in IDS and p.stem not in pozdnie
            and "sborka" not in json.loads(p.read_text(encoding="utf-8"))]


def test_tablicy_12_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = tekst()
    assert "Попытки № 825–848 (12 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 825" in t and '"bez_luchshih_dnej": 3' in t
    assert [rows[h]["sem"] for h in IDS] == ["odin"] * 4 + ["limit"] * 4 + ["sobytie"] * 3 + ["limit"]
    assert [rows[h]["ms"] for h in IDS[:4]] == [1, 3, None, 3] and [rows[h]["otn"] for h in IDS[:4]] == [None, None, True, True]
    assert [rows[h]["limit"] for h in IDS[4:8]] == [(0.5, 1), (1.0, 1), (0.5, 2), (1.0, 1)] and rows["AB12"]["limit"] == (0.5, 1)
    assert [rows[h]["sob"] for h in IDS[8:]] == [(3, 3), (5, 10), (5, 10), (5, 10)] and rows["AB05"]["sob"] is None
    assert [rows[h]["i06"] for h in IDS[4:]] == [True, True, True, False, True, True, False, True]
    assert "`limit` (AB05–AB08, AB12)" in t and "`sobytie` (AB09–AB11)" in t


@pytest.mark.parametrize("hid", IDS)
def test_ab_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", ["AB05", "AB06", "AB07", "AB09", "AB10", "AB12"])
def test_na_baze_i06_pole_v_pole(hid):
    j, i = zag(hid), zag("I06")
    for sid in ("S1", "S2"):
        for k in ("tf_signala", "tf_vhoda", "sessii", "napravleniya", "vhod", "trend", "rynok", "vyhod", "parametry"):
            assert j[sid][k] == i[sid][k], (hid, sid, k)
        assert set(j[sid]) - set(i[sid]) <= {"dop", "vhod_limit"} and set(i[sid]) <= set(j[sid]), (hid, sid)
    assert j["S1"].get("dop") == j["S2"].get("dop") and j["S1"].get("vhod_limit") == j["S2"].get("vhod_limit")


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True and v.S1.sessii == v.S2.sessii == "osnovnaya"
    i = IDS.index(hid)
    tf = "10m" if i < 4 else "1d"
    assert v.S1.tf_signala == v.S2.tf_signala == v.S1.tf_vhoda == v.S2.tf_vhoda == tf
    if i < 4:
        assert (v.S1.razryv_otkr.sila, v.S2.razryv_otkr.sila) == ("z", "polosa_razryva") and v.S1.vhod_limit is None
    else:
        assert v.S1.razryv_otkr is None and v.S1.vhod_limit == v.S2.vhod_limit and v.S1.dop.sobytie == v.S2.dop.sobytie


def test_osobye_stroki_po_tekstu_karty():
    z = lambda h: variant.zagruzit(VAR / f"{h}.json")
    for h in IDS[:4]:
        a, b = z(h).S1.razryv_otkr, z(h).S2.razryv_otkr
        assert (a.okno, b.okno, a.porog, b.porog) == (20, 60, 2.0, 4.0) and a.cel == b.cel == 0.5, h
        assert a.vyhod_vremya is None and b.vyhod_vremya is None and a.maks is None and b.maks is None, h
        assert a.stop is None and b.stop is None and z(h).S1.napravleniya == z(h).S2.napravleniya == "obe", h
        assert a.maks_signalov == b.maks_signalov and a.otnositelno_indeksa == b.otnositelno_indeksa, h
    assert [z(h).S1.razryv_otkr.maks_signalov for h in IDS[:4]] == [1, 3, None, 3]
    assert [z(h).S2.razryv_otkr.otnositelno_indeksa for h in IDS[:4]] == [None, None, True, True]
    assert [(z(h).S1.vhod_limit.x, z(h).S1.vhod_limit.dnej) for h in IDS[4:8]] == [(0.5, 1), (1.0, 1), (0.5, 2), (1.0, 1)]
    a, b = z("AB08").S1, z("AB08").S2
    assert a.vhod.baza == b.vhod.baza == "cena" and (a.vhod.okno, a.vhod.porog) == (20, 2.0) and a.napravleniya == "dlinnye"
    assert a.vyhod.srednyaya.tip == "z" and a.vyhod.srednyaya.z == 0.5 and b.vyhod.srednyaya.tip == "peresechenie"
    assert a.vyhod.max_bar == b.vyhod.max_bar == 5 and a.vyhod.pauza == 0 and a.trend.rezhim == "net" and a.rynok.rezhim == "net"
    assert [(z(h).S1.dop.sobytie.do, z(h).S1.dop.sobytie.posle) for h in IDS[8:]] == [(3, 3), (5, 10), (5, 10), (5, 10)]
    assert z("AB11").S1.vhod_limit is None and z("AB09").S1.vhod_limit is None
    assert z("AB12").S2.vhod_limit.x == 0.5 and z("AB12").S2.vhod_limit.dnej == 1 and z("AB05").S1.dop.sobytie is None


def test_heshi_12_razlichny_i_otlichny_ot_prezhnih():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 12, sorted(h.items())
    prezhnie = prezhnie_json()
    chuzhie = {variant.hesh(variant.zagruzit(p)) for p in prezhnie}
    assert len(prezhnie) >= 390 and len(chuzhie) >= 390
    assert not (set(h.values()) & chuzhie)


def blok(v):
    """Правила без id, описания, семейства, оговорки: (den, dividendy, S1, S2) — нормализованно, с умолчаниями загрузчика."""
    return (v.den, v.dividendy, dataclasses.asdict(v.S1), dataclasses.asdict(v.S2))


def test_net_povtorov_prezhnih_pravil_celikom():
    prezhnie = {p.stem: blok(variant.zagruzit(p)) for p in prezhnie_json()}
    assert len(prezhnie) >= 390
    for hid in IDS:
        b = blok(variant.zagruzit(VAR / f"{hid}.json"))
        sovpali = sorted(k for k, p in prezhnie.items() if p == b)
        assert sovpali == [], (hid, sovpali)
    novye = [blok(variant.zagruzit(VAR / f"{hid}.json")) for hid in IDS]
    assert all(novye[i] != novye[j] for i in range(12) for j in range(i))
    assert all(n[2] != n[3] for n in novye)
    q14 = blok(variant.zagruzit(VAR / "Q14.json"))                                    # самопроверка ловушки
    assert [k for k, p in prezhnie.items() if p == q14] == ["Q14"]


def test_spisok_i_klyuchi_kartochki_kruga_24():
    k = json.loads((VAR / "KARTOCHKA_24.json").read_text(encoding="utf-8"))
    assert k == {"karta": 24, "varianty": IDS, "popytka_nachalo": 825, "opredelenie": "s_dividendami", "shkala": "kalendarnaya",
                 "bez_luchshih_dnej": 3}
    assert len(k["varianty"]) == 12 and sorted(p.stem for p in VAR.glob("AB[0-9][0-9].json")) == IDS


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_24_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(272, 272 + len(nomera))) and len(nomera) >= 10
    for tema in ("maks_signalov", "otnositelno_indeksa", "`vhod_limit`", "`dop.sobytie`", "`polosa_razryva`", "`cel`", "`okno`",
                 "`vyhod_vremya = null`", "`obe`", "10m", "1d", "`peresechenie`", "`max_bar`", "`limit`", "`sobytie`", "Р1–Р271", "825", "K37",
                 "sessii = osnovnaya", "den = osnovnaya", "bez_luchshih_dnej", "`null`", "`dlinnye`", "I06", "`razryv_otkr_odin`"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    s = lambda sid, blok_, k, v: (lambda m: m[sid][blok_].__setitem__(k, v))
    top = lambda sid, k, v: (lambda m: m[sid].__setitem__(k, v))
    cases = [
        ("AB01", s("S1", "razryv_otkr", "maks_signalov", 3), ["S1"]), ("AB01", s("S2", "razryv_otkr", "maks_signalov", None), ["S2"]),
        ("AB02", s("S1", "razryv_otkr", "maks_signalov", 1), ["S1"]), ("AB03", s("S2", "razryv_otkr", "maks_signalov", 3), ["S2"]),
        ("AB01", s("S1", "razryv_otkr", "otnositelno_indeksa", True), ["S1"]), ("AB03", s("S2", "razryv_otkr", "otnositelno_indeksa", None), ["S2"]),
        ("AB04", s("S1", "razryv_otkr", "otnositelno_indeksa", None), ["S1"]), ("AB02", s("S2", "razryv_otkr", "otnositelno_indeksa", True), ["S2"]),
        ("AB01", s("S1", "razryv_otkr", "maks", 6.0), ["S1"]), ("AB02", s("S2", "razryv_otkr", "stop", 1.0), ["S2"]),
        ("AB01", s("S1", "razryv_otkr", "sila", "polosa_razryva"), ["S1"]), ("AB01", s("S2", "razryv_otkr", "sila", "z"), ["S2"]),
        ("AB01", s("S1", "razryv_otkr", "okno", 60), ["S1"]), ("AB01", s("S2", "razryv_otkr", "okno", 20), ["S2"]),
        ("AB01", s("S1", "razryv_otkr", "porog", 4.0), ["S1"]), ("AB01", s("S2", "razryv_otkr", "porog", 2.0), ["S2"]),
        ("AB01", s("S1", "razryv_otkr", "cel", None), ["S1"]), ("AB01", s("S2", "razryv_otkr", "cel", 1.0), ["S2"]),
        ("AB01", s("S1", "razryv_otkr", "vyhod_vremya", "15:50"), ["S1"]),
        ("AB01", top("S1", "napravleniya", "dlinnye"), ["S1"]), ("AB01", top("S2", "napravleniya", "korotkie"), ["S2"]),
        ("AB01", top("S1", "trend", {**TREND200}), ["S1"]), ("AB01", top("S2", "tf_signala", "1d"), ["S2"]),
        ("AB01", top("S1", "sessii", "vse"), ["S1"]),
        ("AB05", top("S1", "vhod_limit", {"x": 1.0, "dnej": 1}), ["S1"]), ("AB05", top("S2", "vhod_limit", {"x": 0.5, "dnej": 2}), ["S2"]),
        ("AB06", lambda m: m["S2"].pop("vhod_limit"), ["S2"]), ("AB07", top("S1", "vhod_limit", {"x": 0.5, "dnej": 1}), ["S1"]),
        ("AB08", top("S2", "vhod_limit", {"x": 0.5, "dnej": 1}), ["S2"]), ("AB08", top("S1", "vhod_limit", {"x": 1.0, "dnej": 2}), ["S1"]),
        ("AB09", top("S1", "vhod_limit", {"x": 0.5, "dnej": 1}), ["S1"]), ("AB11", top("S2", "vhod_limit", {"x": 1.0, "dnej": 1}), ["S2"]),
        ("AB09", s("S1", "dop", "sobytie", {"do": 5, "posle": 10}), ["S1"]), ("AB10", s("S2", "dop", "sobytie", {"do": 3, "posle": 3}), ["S2"]),
        ("AB10", s("S1", "dop", "sobytie", {"do": 5, "posle": 3}), ["S1"]), ("AB10", s("S2", "dop", "sobytie", {"do": 3, "posle": 10}), ["S2"]),
        ("AB11", lambda m: m["S1"].pop("dop"), ["S1"]), ("AB12", lambda m: m["S2"].pop("dop"), ["S2"]),
        ("AB12", s("S1", "dop", "sobytie", {"do": 10, "posle": 5}), ["S1"]), ("AB05", top("S1", "dop", {"sobytie": {"do": 3, "posle": 3}}), ["S1"]),
        ("AB12", top("S1", "vhod_limit", {"x": 0.5, "dnej": 2}), ["S1"]), ("AB12", lambda m: m["S2"].pop("vhod_limit"), ["S2"]),
        ("AB05", s("S1", "vhod", "porog", 1.5), ["S1"]), ("AB08", s("S2", "vhod", "porog", 1.0), ["S2"]),
        ("AB08", s("S1", "vhod", "okno", 50), ["S1"]), ("AB08", s("S2", "vhod", "baza", "otnositelno_indeksa"), ["S2"]),
        ("AB08", s("S1", "vhod", "razvorot", True), ["S1"]),
        ("AB08", s("S1", "vyhod", "max_bar", 3), ["S1"]), ("AB05", s("S2", "vyhod", "max_bar", 3), ["S2"]),
        ("AB08", s("S2", "vyhod", "pauza", 1), ["S2"]),
        ("AB08", s("S1", "vyhod", "srednyaya", {"tip": "peresechenie"}), ["S1"]), ("AB11", s("S2", "vyhod", "srednyaya", {"tip": "z", "z": 0.5}), ["S2"]),
        ("AB08", top("S1", "trend", {**TREND200}), ["S1"]), ("AB11", top("S2", "rynok", {"rezhim": "vyshe", "tf": "1d", "okno": 200}), ["S2"]),
        ("AB05", lambda m: m["S1"].pop("rynok"), ["S1"]), ("AB05", s("S2", "rynok", "okno", 100), ["S2"]),
        ("AB09", s("S1", "vhod", "okno", 20), ["S1"]), ("AB10", s("S2", "trend", "okno", 100), ["S2"]),
        ("AB10", s("S1", "vyhod", "max_bar", 3), ["S1"]), ("AB09", top("S2", "napravleniya", "obe"), ["S2"]),
        ("AB01", lambda m: m.__setitem__("den", "fajl"), ["den"]), ("AB01", lambda m: m.__setitem__("dividendy", False), ["dividendy"]),
        ("AB01", lambda m: m.__setitem__("semejstvo", "limit"), ["semejstvo"]), ("AB05", lambda m: m.__setitem__("semejstvo", "sobytie"), ["semejstvo"]),
        ("AB09", lambda m: m.__setitem__("semejstvo", "limit"), ["semejstvo"]), ("AB12", lambda m: m.__setitem__("semejstvo", "sobytie"), ["semejstvo"]),
        ("AB01", lambda m: m.__setitem__("ogovorka", OGOV["limit"]), ["ogovorka"]),
        ("AB01", lambda m: m.__setitem__("id", "AB02"), ["id"]), ("AB01", lambda m: m.__setitem__("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    assert sverit("AB01", zag("AB02"), rows) != []                                    # карточка другого варианта
    assert zag("AB09")["S1"]["dop"] == {"sobytie": {"do": 3, "posle": 3}} and zag("AB12")["S2"]["vhod_limit"] == {"x": 0.5, "dnej": 1}
