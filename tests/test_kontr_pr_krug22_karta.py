"""K15-22a, круг 22: 12 карточек `varianty/Z01.json … Z12.json` равны таблицам и разделам «Общее» `KARTOCHKA_22.md`; все 12 читаются
загрузчиком движка (K35: `impuls`, `dop.obem_z`, `lozhnyj_proboj`); список и три ключа карточки круга; толкования Р251… записаны; вариант
целиком (пара S1+S2, без id, описания, семейства, оговорки) не повторяет ни один прежний вариант.
Ожидание строится из текста карточки (разбор трёх таблиц), не из JSON. Счёта нет: только `variant.zagruzit`, `variant.hesh`.
Мутанты: подмена sila, uroven, порога, окна, vremya, cel, vyhod_vremya, do_vremeni, направлений, тренда, объёма, выхода-средней, max_bar,
ТФ, сессии, семейства, den, dividendy, лишний ключ — ловятся."""
import copy
import dataclasses
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_22.md"
VAR = DOC / "varianty"
IDS = [f"Z{i:02d}" for i in range(1, 13)]
SEM = {"impuls": "impuls", "obem": "obem", "lozh": "lozhnyj_proboj"}
OGOV = {"impuls": "вариант импульса первого часа: см. оговорку KARTOCHKA_22",
        "obem": "дневной вариант объёмной кульминации: см. оговорку KARTOCHKA_22",
        "lozh": "вариант ложного пробоя уровня: см. оговорку KARTOCHKA_22"}


def tekst():
    return KARTA.read_text(encoding="utf-8")


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", "."))


def cel_(s):
    return None if s == "нет" else chislo(s)


def tablicy():
    """{id: dict(sem=..., ...)} — из трёх таблиц раздела «Варианты» карточки."""
    razdel = tekst().split("\n## Варианты\n")[1].split("\n## Шаги")[0]
    r = {}
    for ln in razdel.split("\n"):
        if not re.match(r"^\| Z\d\d \|", ln):
            continue
        c = kletki(ln)
        assert c[0] not in r, ln
        if len(c) == 5:                                                       # импульс: id, vremya, пороги, cel, выход
            p1, p2 = [chislo(x) for x in c[2].split("/")]
            assert p1 == p2 and c[4] == "закрытие дня", ln
            r[c[0]] = dict(sem="impuls", vremya=c[1], porog=p1, cel=cel_(c[3]))
        elif len(c) == 4:                                                     # объём: id, стороны, порог объёма, тренд
            r[c[0]] = dict(sem="obem", nap="obe" if c[1] == "обе" else "dlinnye", oz=chislo(c[2]), trend=c[3])
        else:                                                                 # пробой: id, okno S1, porog S2, стороны, cel, выход
            assert len(c) == 6 and c[5] == "закрытие дня", ln
            r[c[0]] = dict(sem="lozh", okno1=int(c[1]), k=chislo(c[2]), nap="obe" if c[3] == "обе" else "dlinnye", cel=cel_(c[4]))
    return r


def intra(extra):
    return {"tf_signala": "10m", "tf_vhoda": "10m", "sessii": "osnovnaya", **extra, "trend": {"rezhim": "net"},
            "vyhod": {"srednyaya": {"tip": "net"}, "atr_okno": 14, "pauza": 0}, "parametry": {"rezhim": "postoyannye"}}


def ozhidanie(row, sid):
    """Набор правил S1 или S2 по строке таблицы карточки и общим условиям раздела."""
    s1 = sid == "S1"
    if row["sem"] == "impuls":
        return intra({"napravleniya": "obe", "impuls": {
            "sila": "z" if s1 else "polosa", "vremya": row["vremya"], "okno": 60 if s1 else 120, "porog": row["porog"],
            "cel": row["cel"], "vyhod_vremya": None}})
    if row["sem"] == "lozh":
        return intra({"napravleniya": row["nap"], "lozhnyj_proboj": {
            "uroven": "ekstremum" if s1 else "polosa", "okno": row["okno1"] if s1 else 20, "porog": None if s1 else row["k"],
            "do_vremeni": "16:50", "cel": row["cel"], "vyhod_vremya": None}})
    trend = {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False} if row["trend"].startswith("по тренду") else {"rezhim": "net"}
    return {"tf_signala": "1d", "tf_vhoda": "1d", "sessii": "osnovnaya", "napravleniya": row["nap"],
            "vhod": {"okno": 20, "porog": 2.0, "razvorot": False, "baza": "cena"}, "trend": trend,
            "dop": {"obem_z": {"okno": 60, "porog": row["oz"]}},
            "vyhod": {"srednyaya": {"tip": "z", "z": 0.5} if s1 else {"tip": "peresechenie"}, "atr_okno": 14, "pauza": 0, "max_bar": 5},
            "parametry": {"rezhim": "postoyannye"}}


def zag(hid, papka=VAR):
    return json.loads((papka / f"{hid}.json").read_text(encoding="utf-8"))


def sverit(hid, j, rows):
    """Список расхождений карточки j (dict) с ожиданием из таблицы карточки. Пусто — равна."""
    row, bad = rows[hid], []
    if j.get("id") != hid:
        bad.append("id")
    if j.get("semejstvo") != SEM[row["sem"]]:
        bad.append("semejstvo")
    if j.get("ogovorka") != OGOV[row["sem"]]:
        bad.append("ogovorka")
    op = j.get("opisanie", "")
    if hid not in op or "`den = osnovnaya`" not in op or SEM[row["sem"]] not in op:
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
    """Варианты кругов после 22-го — по спискам KARTOCHKA_N.json с N > 22 (новый круг тест не роняет)."""
    return {h for f in VAR.glob("KARTOCHKA_*.json") if int(f.stem.split("_")[1]) > 22
            for h in json.loads(f.read_text(encoding="utf-8"))["varianty"]}


def prezhnie_json():
    pozdnie = pozdnie_varianty()
    return [p for p in VAR.glob("*.json") if not p.stem.startswith("KARTOCHKA") and p.stem not in IDS and p.stem not in pozdnie
            and "sborka" not in json.loads(p.read_text(encoding="utf-8"))]


def test_tablicy_12_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = tekst()
    assert "Попытки № 777–800 (12 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 777" in t and '"bez_luchshih_dnej": 3' in t
    g = lambda k: [rows[h].get(k) for h in IDS]
    assert g("sem") == ["impuls"] * 4 + ["obem"] * 4 + ["lozh"] * 4
    assert g("vremya")[:4] == ["10:50", "10:50", "10:20", "10:50"] and g("porog")[:4] == [2.0, 3.0, 2.5, 2.5]
    assert g("cel")[:4] == [0.5, 0.5, 0.5, None] and g("cel")[8:] == [None, None, 1.0, None]
    assert g("nap")[4:] == ["dlinnye"] * 3 + ["obe"] + ["obe"] * 3 + ["dlinnye"] and g("oz")[4:8] == [2.0, 1.0, 2.0, 2.0]
    assert g("okno1")[8:] == [1, 5, 1, 5] and g("k")[8:] == [2.0, 2.5, 2.0, 2.5]
    assert [rows[h]["trend"].startswith("по тренду") for h in IDS[4:8]] == [False, False, True, False]


@pytest.mark.parametrize("hid", IDS)
def test_z_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True and v.S1.sessii == v.S2.sessii == "osnovnaya"
    i = IDS.index(hid)
    tf = "10m" if i < 4 or i >= 8 else "1d"
    assert v.S1.tf_signala == v.S2.tf_signala == v.S1.tf_vhoda == v.S2.tf_vhoda == tf
    if i < 4:
        assert (v.S1.impuls.sila, v.S2.impuls.sila) == ("z", "polosa") and v.S1.lozhnyj_proboj is None
    elif i < 8:
        assert v.S1.impuls is None and v.S1.lozhnyj_proboj is None and v.S1.dop.obem_z.okno == v.S2.dop.obem_z.okno == 60
    else:
        assert (v.S1.lozhnyj_proboj.uroven, v.S2.lozhnyj_proboj.uroven) == ("ekstremum", "polosa") and v.S1.impuls is None


def test_osobye_stroki_po_tekstu_karty():
    z = lambda h: variant.zagruzit(VAR / f"{h}.json")
    for h in IDS[:4]:
        a, b = z(h).S1.impuls, z(h).S2.impuls
        assert (a.okno, b.okno) == (60, 120) and a.porog == b.porog and a.vremya == b.vremya and a.cel == b.cel
        assert a.vyhod_vremya is None and b.vyhod_vremya is None, h
    assert z("Z04").S1.impuls.cel is None and z("Z04").S2.impuls.cel is None and z("Z03").S1.impuls.vremya == "10:20"
    for h in IDS[4:8]:
        a, b = z(h).S1, z(h).S2
        assert a.dop.obem_z.porog == b.dop.obem_z.porog and a.vhod.okno == b.vhod.okno == 20 and a.vhod.porog == b.vhod.porog == 2.0, h
        assert a.vhod.razvorot is False and b.vhod.razvorot is False and a.vhod.baza == b.vhod.baza == "cena", h
        assert a.vyhod.srednyaya.tip == "z" and a.vyhod.srednyaya.z == 0.5 and b.vyhod.srednyaya.tip == "peresechenie", h
        assert a.vyhod.max_bar == b.vyhod.max_bar == 5 and a.vyhod.pauza == b.vyhod.pauza == 0 and a.rynok.rezhim == b.rynok.rezhim == "net", h
    assert [z(h).S1.napravleniya for h in IDS[4:8]] == ["dlinnye", "dlinnye", "dlinnye", "obe"]
    assert z("Z07").S1.trend.rezhim == z("Z07").S2.trend.rezhim == "po_trendu" and z("Z05").S1.trend.rezhim == "net"
    for h in IDS[8:]:
        a, b = z(h).S1.lozhnyj_proboj, z(h).S2.lozhnyj_proboj
        assert a.porog is None and b.okno == 20 and a.do_vremeni == b.do_vremeni == "16:50" and a.cel == b.cel, h
        assert a.vyhod_vremya is None and b.vyhod_vremya is None and z(h).S1.napravleniya == z(h).S2.napravleniya, h
    assert z("Z11").S1.lozhnyj_proboj.cel == z("Z11").S2.lozhnyj_proboj.cel == 1.0 and z("Z12").S1.napravleniya == "dlinnye"


def test_heshi_12_razlichny_i_otlichny_ot_prezhnih():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 12, sorted(h.items())
    prezhnie = prezhnie_json()
    chuzhie = {variant.hesh(variant.zagruzit(p)) for p in prezhnie}
    assert len(prezhnie) >= 368 and len(chuzhie) >= 368
    assert not (set(h.values()) & chuzhie)


def blok(v):
    """Правила без id, описания, семейства, оговорки: (den, dividendy, S1, S2) — нормализованно, с умолчаниями загрузчика."""
    return (v.den, v.dividendy, dataclasses.asdict(v.S1), dataclasses.asdict(v.S2))


def test_net_povtorov_prezhnih_pravil_celikom():
    prezhnie = {p.stem: blok(variant.zagruzit(p)) for p in prezhnie_json()}
    assert len(prezhnie) >= 368
    for hid in IDS:
        b = blok(variant.zagruzit(VAR / f"{hid}.json"))
        sovpali = sorted(k for k, p in prezhnie.items() if p == b)
        assert sovpali == [], (hid, sovpali)
    novye = [blok(variant.zagruzit(VAR / f"{hid}.json")) for hid in IDS]
    assert all(novye[i] != novye[j] for i in range(12) for j in range(i))
    assert all(n[2] != n[3] for n in novye)
    q14 = blok(variant.zagruzit(VAR / "Q14.json"))                                    # самопроверка ловушки
    assert [k for k, p in prezhnie.items() if p == q14] == ["Q14"]


def test_spisok_i_klyuchi_kartochki_kruga_22():
    k = json.loads((VAR / "KARTOCHKA_22.json").read_text(encoding="utf-8"))
    assert k == {"karta": 22, "varianty": IDS, "popytka_nachalo": 777, "opredelenie": "s_dividendami", "shkala": "kalendarnaya",
                 "bez_luchshih_dnej": 3}
    assert len(k["varianty"]) == 12 and sorted(p.stem for p in VAR.glob("Z[0-9][0-9].json")) == IDS


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_22_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(251, 251 + len(nomera))) and len(nomera) >= 10
    for tema in ("impuls.sila = z", "`polosa`", "`impuls`", "`dop.obem_z`", "`lozhnyj_proboj`", "`ekstremum`", "`cel`", "`okno`",
                 "`vyhod_vremya = null`", "16:50", "`obe`", "10m", "1d", "`peresechenie`", "`max_bar` 5", "`obem`", "Р1–Р250", "777", "K35",
                 "sessii = osnovnaya", "den = osnovnaya", "bez_luchshih_dnej", "`null`", "`po_trendu`", "`dlinnye`"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    s = lambda sid, blok_, k, v: (lambda m: m[sid][blok_].__setitem__(k, v))
    cases = [
        ("Z01", s("S1", "impuls", "porog", 2.5), ["S1"]), ("Z02", s("S2", "impuls", "porog", 2.0), ["S2"]),
        ("Z03", s("S1", "impuls", "vremya", "10:50"), ["S1"]), ("Z01", s("S2", "impuls", "vremya", "10:20"), ["S2"]),
        ("Z01", s("S1", "impuls", "sila", "polosa"), ["S1"]), ("Z01", s("S2", "impuls", "sila", "z"), ["S2"]),
        ("Z01", s("S1", "impuls", "okno", 120), ["S1"]), ("Z01", s("S2", "impuls", "okno", 60), ["S2"]),
        ("Z04", s("S1", "impuls", "cel", 0.5), ["S1"]), ("Z01", s("S2", "impuls", "cel", None), ["S2"]),
        ("Z01", s("S1", "impuls", "vyhod_vremya", "15:50"), ["S1"]),
        ("Z05", s("S1", "dop", "obem_z", {"okno": 60, "porog": 1.0}), ["S1"]), ("Z06", s("S2", "dop", "obem_z", {"okno": 60, "porog": 2.0}), ["S2"]),
        ("Z05", s("S1", "dop", "obem_z", {"okno": 20, "porog": 2.0}), ["S1"]),
        ("Z05", lambda m: m["S2"].pop("dop"), ["S2"]),
        ("Z05", s("S1", "vhod", "okno", 60), ["S1"]), ("Z05", s("S2", "vhod", "porog", 3.0), ["S2"]),
        ("Z05", s("S1", "vhod", "razvorot", True), ["S1"]), ("Z05", s("S2", "vhod", "baza", "otnositelno_indeksa"), ["S2"]),
        ("Z05", s("S1", "vyhod", "max_bar", 10), ["S1"]), ("Z05", s("S2", "vyhod", "pauza", 1), ["S2"]),
        ("Z05", s("S1", "vyhod", "srednyaya", {"tip": "peresechenie"}), ["S1"]), ("Z05", s("S2", "vyhod", "srednyaya", {"tip": "z", "z": 0.5}), ["S2"]),
        ("Z07", s("S1", "trend", "rezhim", "net"), ["S1"]), ("Z05", lambda m: m["S2"].__setitem__("trend", {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False}), ["S2"]),
        ("Z05", lambda m: m["S1"].__setitem__("napravleniya", "obe"), ["S1"]), ("Z08", lambda m: m["S2"].__setitem__("napravleniya", "dlinnye"), ["S2"]),
        ("Z05", lambda m: m["S2"].__setitem__("rynok", {"rezhim": "vyshe", "tf": "1d", "okno": 200}), ["S2"]),
        ("Z09", s("S1", "lozhnyj_proboj", "okno", 5), ["S1"]), ("Z10", s("S1", "lozhnyj_proboj", "okno", 1), ["S1"]),
        ("Z09", s("S2", "lozhnyj_proboj", "porog", 2.5), ["S2"]), ("Z10", s("S2", "lozhnyj_proboj", "porog", 2.0), ["S2"]),
        ("Z09", s("S2", "lozhnyj_proboj", "okno", 60), ["S2"]),
        ("Z09", s("S1", "lozhnyj_proboj", "uroven", "polosa"), ["S1"]), ("Z09", s("S2", "lozhnyj_proboj", "uroven", "ekstremum"), ["S2"]),
        ("Z09", s("S1", "lozhnyj_proboj", "porog", 2.0), ["S1"]),
        ("Z09", s("S1", "lozhnyj_proboj", "do_vremeni", "14:50"), ["S1"]), ("Z09", s("S2", "lozhnyj_proboj", "do_vremeni", "17:50"), ["S2"]),
        ("Z11", s("S1", "lozhnyj_proboj", "cel", None), ["S1"]), ("Z09", s("S2", "lozhnyj_proboj", "cel", 1.0), ["S2"]),
        ("Z09", s("S1", "lozhnyj_proboj", "vyhod_vremya", "15:50"), ["S1"]),
        ("Z12", lambda m: m["S1"].__setitem__("napravleniya", "obe"), ["S1"]), ("Z09", lambda m: m["S2"].__setitem__("napravleniya", "dlinnye"), ["S2"]),
        ("Z01", lambda m: m["S1"].__setitem__("tf_signala", "1d"), ["S1"]), ("Z09", lambda m: m["S2"].__setitem__("tf_vhoda", "1d"), ["S2"]),
        ("Z01", lambda m: m["S1"].__setitem__("sessii", "vse"), ["S1"]),
        ("Z01", lambda m: m["S2"]["vyhod"].__setitem__("max_bar", 5), ["S2"]),
        ("Z01", lambda m: m["S1"].__setitem__("trend", {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False}), ["S1"]),
        ("Z01", lambda m: m.__setitem__("den", "fajl"), ["den"]), ("Z01", lambda m: m.__setitem__("dividendy", False), ["dividendy"]),
        ("Z01", lambda m: m.__setitem__("semejstvo", "obem"), ["semejstvo"]), ("Z05", lambda m: m.__setitem__("semejstvo", "impuls"), ["semejstvo"]),
        ("Z01", lambda m: m.__setitem__("ogovorka", OGOV["obem"]), ["ogovorka"]),
        ("Z01", lambda m: m.__setitem__("id", "Z02"), ["id"]), ("Z01", lambda m: m.__setitem__("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    assert sverit("Z01", zag("Z02"), rows) != []                                       # карточка другого варианта
    assert zag("Z05")["S1"]["dop"] == {"obem_z": {"okno": 60, "porog": 2.0}} and zag("Z12")["S2"]["napravleniya"] == "dlinnye"
