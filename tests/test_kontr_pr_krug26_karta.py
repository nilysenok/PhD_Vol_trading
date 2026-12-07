"""K15-26, круг 26: 12 карточек `varianty/AD01.json … AD12.json` равны таблицам и разделам «Общее» `KARTOCHKA_26.md`; все 12 читаются
загрузчиком движка (K39: `ves.mnozhitel`, `impuls.maks_signalov`; K28 `sila = polosa` у разрыва); S1 AD01–AD04 тождественна S1 AC01;
AD05–AD08 отличаются от AC01 только названными полями; список и три ключа карточки круга; толкования Р295… записаны; вариант целиком
(пара S1+S2, без id, описания, семейства, оговорки) не повторяет ни один прежний вариант.
Ожидание строится из текста карточки (разбор трёх таблиц), не из JSON кругов; AC01 берётся из файла только в тестах «отличается от AC01».
Счёта нет: только `variant.zagruzit`, `variant.hesh`.
Мутанты: подмена sila, окна, порога, maks_signalov, ves (значение, место, отсутствие), vremya, cel, vyhod_vremya, maks, stop, otn_10,
направлений, тренда, tf, семейства, den, dividendy, лишний ключ — ловятся."""
import copy
import dataclasses
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_26.md"
VAR = DOC / "varianty"
IDS = [f"AD{i:02d}" for i in range(1, 13)]
SEM = {"polosa": "razryv_otkr_odin", "ves": "razryv_otkr_ves", "impuls": "impuls_odin"}
OGOV = {"polosa": "вариант одиночного разрыва на открытии: см. оговорку KARTOCHKA_26",
        "ves": "вариант одиночного разрыва с весом: см. оговорку KARTOCHKA_26",
        "impuls": "вариант одиночного импульса первого часа: см. оговорку KARTOCHKA_26"}
TREND200 = {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False}


def tekst():
    return KARTA.read_text(encoding="utf-8")


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", "."))


def tablicy():
    """{id: dict(sem, ...)} — из трёх таблиц карточки (S2 по полосе: 3 колонки; веса: 4; импульс: 4)."""
    t = tekst()
    pol = t.split("### Одиночный разрыв, S2 по полосе")[1].split("### Веса и больше сделок")[0]
    ves = t.split("### Веса и больше сделок")[1].split("### Одиночный импульс первого часа")[0]
    imp = t.split("### Одиночный импульс первого часа")[1].split("\nФайлы — ")[0]
    r = {}
    for ln in pol.split("\n"):
        if re.match(r"^\| AD\d\d \|", ln):
            c = kletki(ln)
            assert len(c) == 3 and c[0] not in r, ln
            r[c[0]] = dict(sem="polosa", okno2=int(c[1]), por2=chislo(c[2]))
    for ln in ves.split("\n"):
        if re.match(r"^\| AD\d\d \|", ln):
            c = kletki(ln)
            assert len(c) == 4 and c[0] not in r, ln
            r[c[0]] = dict(sem="ves", por1=chislo(c[1]), ms=int(c[2]), mn=None if c[3] == "нет" else chislo(c[3]))
    for ln in imp.split("\n"):
        if re.match(r"^\| AD\d\d \|", ln):
            c = kletki(ln)
            assert len(c) == 4 and c[0] not in r, ln
            p1, p2 = (chislo(x) for x in c[2].split(" / "))
            r[c[0]] = dict(sem="impuls", vremya=c[1], por=(p1, p2), ms=int(c[3]))
    return r


def zag(hid, papka=VAR):
    return json.loads((papka / f"{hid}.json").read_text(encoding="utf-8"))


def razryv(sila, okno, porog, ms, mn):
    r = {"tf_signala": "10m", "tf_vhoda": "10m", "sessii": "osnovnaya", "napravleniya": "obe",
         "razryv_otkr": {"sila": sila, "okno": okno, "porog": porog, "maks": None, "stop": None, "cel": 0.5, "vyhod_vremya": None,
                         "maks_signalov": ms, "otnositelno_indeksa": None, "otn_10": None},
         "trend": {"rezhim": "net"}, "vyhod": {"srednyaya": {"tip": "net"}, "atr_okno": 14, "pauza": 0},
         "parametry": {"rezhim": "postoyannye"}}
    if mn is not None:
        r["ves"] = {"mnozhitel": mn}
    return r


def impuls(s1, row):
    return {"tf_signala": "10m", "tf_vhoda": "10m", "sessii": "osnovnaya", "napravleniya": "obe",
            "impuls": {"sila": "z" if s1 else "polosa", "vremya": row["vremya"], "okno": 60 if s1 else 120, "porog": row["por"][0 if s1 else 1],
                       "cel": 0.5, "vyhod_vremya": None, "maks_signalov": row["ms"]},
            "trend": {"rezhim": "net"}, "vyhod": {"srednyaya": {"tip": "net"}, "atr_okno": 14, "pauza": 0},
            "parametry": {"rezhim": "postoyannye"}}


def ozhidanie(row, sid):
    """Набор правил S1 или S2 по строке таблицы карточки и общим условиям разделов."""
    s1 = sid == "S1"
    if row["sem"] == "polosa":
        return razryv("z", 20, 2.0, 5, None) if s1 else razryv("polosa", row["okno2"], row["por2"], 5, None)
    if row["sem"] == "ves":
        return razryv("z", 20, row["por1"], row["ms"], row["mn"]) if s1 else razryv("polosa_razryva", 60, 4.0, row["ms"], row["mn"])
    return impuls(s1, row)


def sverit(hid, j, rows):
    """Список расхождений карточки j (dict) с ожиданием из таблицы карточки. Пусто — равна."""
    row, bad = rows[hid], []
    vid = "ves" if row["sem"] == "ves" and row["mn"] is not None else "polosa" if row["sem"] != "impuls" else "impuls"   # Р300: AD07, AD08 — odin
    if j.get("id") != hid:
        bad.append("id")
    if j.get("semejstvo") != SEM[vid]:
        bad.append("semejstvo")
    if j.get("ogovorka") != OGOV[vid]:
        bad.append("ogovorka")
    op = j.get("opisanie", "")
    if hid not in op or "`den = osnovnaya`" not in op or SEM[vid] not in op:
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
    """Варианты кругов после 26-го — по спискам KARTOCHKA_N.json с N > 26 (новый круг тест не роняет)."""
    return {h for f in VAR.glob("KARTOCHKA_*.json") if int(f.stem.split("_")[1]) > 26
            for h in json.loads(f.read_text(encoding="utf-8"))["varianty"]}


def prezhnie_json():
    pozdnie = pozdnie_varianty()
    return [p for p in VAR.glob("*.json") if not p.stem.startswith("KARTOCHKA") and p.stem not in IDS and p.stem not in pozdnie
            and "sborka" not in json.loads(p.read_text(encoding="utf-8"))]


def razlichiya(a, b, put=""):
    """Множество путей, по которым dict a и b различаются (в том числе отсутствующие ключи)."""
    if not (isinstance(a, dict) and isinstance(b, dict)):
        return set() if a == b else {put}
    r = set()
    for k in set(a) | set(b):
        r |= razlichiya(a.get(k, "<нет>"), b.get(k, "<нет>"), f"{put}/{k}")
    return r


def test_tablicy_12_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = tekst()
    assert "Попытки № 873–896 (12 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 873" in t and '"bez_luchshih_dnej": 3' in t
    assert [rows[h]["sem"] for h in IDS] == ["polosa"] * 4 + ["ves"] * 4 + ["impuls"] * 4
    assert [(rows[h]["okno2"], rows[h]["por2"]) for h in IDS[:4]] == [(20, 2.0), (20, 2.5), (60, 2.0), (20, 3.0)]
    assert [(rows[h]["por1"], rows[h]["ms"], rows[h]["mn"]) for h in IDS[4:8]] == [(2.0, 5, 3.4), (2.0, 5, 2.0), (1.5, 5, None), (2.0, 7, None)]
    assert [(rows[h]["vremya"], rows[h]["por"], rows[h]["ms"]) for h in IDS[8:]] == [
        ("10:50", (2.5, 2.5), 3), ("10:50", (2.0, 2.0), 5), ("11:50", (2.5, 2.5), 3), ("10:20", (3.0, 3.0), 3)]
    assert "`razryv_otkr_odin`" in t and "`razryv_otkr_ves`" in t and "`impuls_odin`" in t


@pytest.mark.parametrize("hid", IDS)
def test_ad_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS[:4])
def test_s1_ad01_ad04_tozhdestvenna_ac01(hid):
    assert zag(hid)["S1"] == zag("AC01")["S1"]
    assert zag(hid)["S2"]["razryv_otkr"]["sila"] == "polosa" and zag(hid)["S2"]["razryv_otkr"]["maks_signalov"] == 5


@pytest.mark.parametrize("hid,nazvano", [
    ("AD05", {"/S1/ves", "/S2/ves", "/id", "/opisanie", "/semejstvo", "/ogovorka"}),
    ("AD06", {"/S1/ves", "/S2/ves", "/id", "/opisanie", "/semejstvo", "/ogovorka"}),
    ("AD07", {"/S1/razryv_otkr/porog", "/id", "/opisanie", "/ogovorka"}),
    ("AD08", {"/S1/razryv_otkr/maks_signalov", "/S2/razryv_otkr/maks_signalov", "/id", "/opisanie", "/ogovorka"}),
])
def test_ad_otlichayutsya_ot_ac01_tolko_nazvannym(hid, nazvano):
    assert razlichiya(zag(hid), zag("AC01")) == nazvano, hid


def test_ves_u_obeih_strategij_i_chestnost():
    for h, mn in (("AD05", 3.4), ("AD06", 2.0)):
        j = zag(h)
        assert j["S1"]["ves"] == j["S2"]["ves"] == {"mnozhitel": mn}
        assert mn * j["S1"]["razryv_otkr"]["maks_signalov"] <= 17 + 1e-12
    assert all("ves" not in zag(h)[s] for h in IDS if h not in ("AD05", "AD06") for s in ("S1", "S2"))


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True and v.S1.sessii == v.S2.sessii == "osnovnaya"
    assert v.S1.tf_signala == v.S2.tf_signala == v.S1.tf_vhoda == v.S2.tf_vhoda == "10m"
    i = IDS.index(hid)
    if i < 8:
        assert v.S1.impuls is None and v.S1.razryv_otkr.sila == "z"
        assert v.S2.razryv_otkr.sila == ("polosa" if i < 4 else "polosa_razryva")
    else:
        assert v.S1.razryv_otkr is None and (v.S1.impuls.sila, v.S2.impuls.sila) == ("z", "polosa")
        assert (v.S1.impuls.okno, v.S2.impuls.okno) == (60, 120) and v.S1.impuls.maks_signalov == v.S2.impuls.maks_signalov


def test_osobye_stroki_po_tekstu_karty():
    z = lambda h: variant.zagruzit(VAR / f"{h}.json")
    for h, okno, porog in (("AD01", 20, 2.0), ("AD02", 20, 2.5), ("AD03", 60, 2.0), ("AD04", 20, 3.0)):
        a, b = z(h).S1.razryv_otkr, z(h).S2.razryv_otkr
        assert (a.okno, a.porog, b.okno, b.porog) == (20, 2.0, okno, porog) and a.cel == b.cel == 0.5, h
        assert a.maks_signalov == b.maks_signalov == 5 and a.otn_10 is None and b.otn_10 is None, h
        assert z(h).S1.napravleniya == z(h).S2.napravleniya == "obe" and z(h).S1.ves is None and z(h).S2.ves is None, h
    for h, p1, ms, mn in (("AD05", 2.0, 5, 3.4), ("AD06", 2.0, 5, 2.0), ("AD07", 1.5, 5, None), ("AD08", 2.0, 7, None)):
        a, b = z(h).S1, z(h).S2
        assert (a.razryv_otkr.porog, b.razryv_otkr.porog, b.razryv_otkr.okno) == (p1, 4.0, 60), h
        assert a.razryv_otkr.maks_signalov == b.razryv_otkr.maks_signalov == ms, h
        assert (a.ves is None) == (b.ves is None) == (mn is None), h
        if mn is not None:
            assert a.ves.mnozhitel == b.ves.mnozhitel == mn, h
    for h, vr, p, ms in (("AD09", "10:50", 2.5, 3), ("AD10", "10:50", 2.0, 5), ("AD11", "11:50", 2.5, 3), ("AD12", "10:20", 3.0, 3)):
        for s in (z(h).S1, z(h).S2):
            assert (s.impuls.vremya, s.impuls.porog, s.impuls.maks_signalov, s.impuls.cel) == (vr, p, ms, 0.5), h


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


def test_spisok_i_klyuchi_kartochki_kruga_26():
    k = json.loads((VAR / "KARTOCHKA_26.json").read_text(encoding="utf-8"))
    assert k == {"karta": 26, "varianty": IDS, "popytka_nachalo": 873, "opredelenie": "s_dividendami", "shkala": "kalendarnaya",
                 "bez_luchshih_dnej": 3}
    assert len(k["varianty"]) == 12 and sorted(p.stem for p in VAR.glob("AD[0-9][0-9].json")) == IDS


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_26_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(295, 295 + len(nomera))) and len(nomera) >= 8
    for tema in ("maks_signalov", "`ves", "mnozhitel: 3,4", "`polosa`", "`polosa_razryva`", "`cel`", "`okno`", "`porog`", "`vyhod_vremya = null`",
                 "`obe`", "10m", "`impuls`", "`razryv_otkr_odin`", "`razryv_otkr_ves`", "`impuls_odin`", "Р1–Р294", "873", "K39", "K28",
                 "sessii = osnovnaya", "den = osnovnaya", "bez_luchshih_dnej", "`null`", "AC01", "у обеих стратегий"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    s = lambda sid, blok_, k, v: (lambda m: m[sid][blok_].__setitem__(k, v))
    top = lambda sid, k, v: (lambda m: m[sid].__setitem__(k, v))
    cases = [
        ("AD01", s("S2", "razryv_otkr", "sila", "polosa_razryva"), ["S2"]), ("AD01", s("S1", "razryv_otkr", "sila", "polosa"), ["S1"]),
        ("AD01", s("S2", "razryv_otkr", "okno", 60), ["S2"]), ("AD03", s("S2", "razryv_otkr", "okno", 20), ["S2"]),
        ("AD02", s("S2", "razryv_otkr", "porog", 2.0), ["S2"]), ("AD04", s("S2", "razryv_otkr", "porog", 2.5), ["S2"]),
        ("AD01", s("S1", "razryv_otkr", "porog", 2.5), ["S1"]), ("AD01", s("S1", "razryv_otkr", "okno", 60), ["S1"]),
        ("AD01", s("S2", "razryv_otkr", "maks_signalov", 7), ["S2"]), ("AD02", s("S1", "razryv_otkr", "maks_signalov", None), ["S1"]),
        ("AD01", s("S2", "razryv_otkr", "cel", None), ["S2"]), ("AD01", s("S1", "razryv_otkr", "vyhod_vremya", "15:50"), ["S1"]),
        ("AD01", s("S2", "razryv_otkr", "maks", 6.0), ["S2"]), ("AD01", s("S1", "razryv_otkr", "stop", 1.0), ["S1"]),
        ("AD01", s("S2", "razryv_otkr", "otn_10", True), ["S2"]), ("AD01", top("S2", "ves", {"mnozhitel": 2.0}), ["S2"]),
        ("AD05", s("S1", "ves", "mnozhitel", 2.0), ["S1"]), ("AD05", s("S2", "ves", "mnozhitel", 2.0), ["S2"]),
        ("AD06", s("S2", "ves", "mnozhitel", 3.4), ["S2"]), ("AD05", lambda m: m["S2"].pop("ves"), ["S2"]),
        ("AD06", lambda m: m["S1"].pop("ves"), ["S1"]), ("AD07", top("S1", "ves", {"mnozhitel": 2.0}), ["S1"]),
        ("AD08", top("S2", "ves", {"mnozhitel": 2.0}), ["S2"]), ("AD05", s("S1", "razryv_otkr", "maks_signalov", 7), ["S1"]),
        ("AD05", s("S2", "razryv_otkr", "maks_signalov", 3), ["S2"]), ("AD05", s("S1", "razryv_otkr", "porog", 1.5), ["S1"]),
        ("AD05", s("S2", "razryv_otkr", "sila", "polosa"), ["S2"]), ("AD05", s("S2", "razryv_otkr", "porog", 2.0), ["S2"]),
        ("AD07", s("S1", "razryv_otkr", "porog", 2.0), ["S1"]), ("AD07", s("S2", "razryv_otkr", "porog", 1.5), ["S2"]),
        ("AD08", s("S1", "razryv_otkr", "maks_signalov", 5), ["S1"]), ("AD08", s("S2", "razryv_otkr", "maks_signalov", 5), ["S2"]),
        ("AD01", top("S1", "napravleniya", "dlinnye"), ["S1"]), ("AD05", top("S2", "napravleniya", "korotkie"), ["S2"]),
        ("AD01", top("S1", "trend", {**TREND200}), ["S1"]), ("AD01", top("S2", "tf_signala", "1d"), ["S2"]),
        ("AD01", top("S1", "sessii", "vse"), ["S1"]), ("AD05", lambda m: m["S2"].pop("razryv_otkr"), ["S2"]),
        ("AD09", s("S1", "impuls", "maks_signalov", 5), ["S1"]), ("AD10", s("S2", "impuls", "maks_signalov", 3), ["S2"]),
        ("AD09", s("S1", "impuls", "maks_signalov", None), ["S1"]), ("AD09", s("S2", "impuls", "vremya", "11:50"), ["S2"]),
        ("AD11", s("S1", "impuls", "vremya", "10:50"), ["S1"]), ("AD12", s("S2", "impuls", "vremya", "10:50"), ["S2"]),
        ("AD09", s("S1", "impuls", "porog", 2.0), ["S1"]), ("AD10", s("S2", "impuls", "porog", 2.5), ["S2"]),
        ("AD12", s("S1", "impuls", "porog", 2.5), ["S1"]), ("AD09", s("S1", "impuls", "okno", 120), ["S1"]),
        ("AD09", s("S2", "impuls", "okno", 60), ["S2"]), ("AD09", s("S2", "impuls", "sila", "z"), ["S2"]),
        ("AD09", s("S1", "impuls", "sila", "polosa"), ["S1"]), ("AD09", s("S1", "impuls", "cel", None), ["S1"]),
        ("AD09", s("S2", "impuls", "vyhod_vremya", "15:50"), ["S2"]), ("AD09", top("S1", "napravleniya", "dlinnye"), ["S1"]),
        ("AD10", top("S2", "ves", {"mnozhitel": 2.0}), ["S2"]), ("AD11", top("S1", "trend", {**TREND200}), ["S1"]),
        ("AD01", lambda m: m.__setitem__("den", "fajl"), ["den"]), ("AD01", lambda m: m.__setitem__("dividendy", False), ["dividendy"]),
        ("AD01", lambda m: m.__setitem__("semejstvo", "impuls_odin"), ["semejstvo"]),
        ("AD05", lambda m: m.__setitem__("semejstvo", "razryv_otkr_odin"), ["semejstvo"]),
        ("AD07", lambda m: m.__setitem__("semejstvo", "razryv_otkr_ves"), ["semejstvo"]),
        ("AD09", lambda m: m.__setitem__("semejstvo", "impuls"), ["semejstvo"]),
        ("AD01", lambda m: m.__setitem__("ogovorka", OGOV["impuls"]), ["ogovorka"]),
        ("AD01", lambda m: m.__setitem__("id", "AD02"), ["id"]), ("AD01", lambda m: m.__setitem__("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    assert sverit("AD01", zag("AD02"), rows) != []                                    # карточка другого варианта
    assert zag("AD05")["S1"]["ves"] == {"mnozhitel": 3.4} and zag("AD09")["S2"]["impuls"]["maks_signalov"] == 3
