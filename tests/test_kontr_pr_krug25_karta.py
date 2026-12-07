"""K15-25a, круг 25: 12 карточек `varianty/AC01.json … AC12.json` равны таблицам и разделам «Общее» `KARTOCHKA_25.md`; все 12 читаются
загрузчиком движка (K37/K38: `razryv_otkr.maks_signalov/otn_10`, `otbor.oborot`, `tf_signala` 1h/4h); AC09, AC10 совпадают с `I06.json`, AC11, AC12 —
с `X11.json` поле в поле плюс `otbor.oborot`; список и три ключа карточки круга; толкования Р284… записаны; вариант целиком (пара S1+S2, без id,
описания, семейства, оговорки) не повторяет ни один прежний вариант.
Ожидание строится из текста карточки (разбор трёх таблиц) и файлов I06, X11, не из JSON кругов. Счёта нет: только `variant.zagruzit`, `variant.hesh`.
Мутанты: подмена sila, окна, порога, maks_signalov, otn_10, cel, vyhod_vremya, maks, stop, направлений, тренда, рынка, tf, vhod, max_bar,
выхода-средней, otbor.oborot (okno, n, storona, место), семейства, den, dividendy, лишний ключ — ловятся."""
import copy
import dataclasses
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_25.md"
VAR = DOC / "varianty"
IDS = [f"AC{i:02d}" for i in range(1, 13)]
SEM = {"odin": "razryv_otkr_odin", "chas": "i06_chas", "oborot": "otbor_oborot"}
OGOV = {"odin": "вариант одиночного разрыва на открытии: см. оговорку KARTOCHKA_25",
        "chas": "вариант правила I06 на часовых барах: см. оговорку KARTOCHKA_25",
        "oborot": "вариант отбора бумаг по обороту: см. оговорку KARTOCHKA_25"}
TREND200 = {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False}
TOP = ("tf_signala", "tf_vhoda", "sessii", "napravleniya", "vhod", "trend", "rynok", "vyhod")


def tekst():
    return KARTA.read_text(encoding="utf-8")


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", "."))


def tablicy():
    """{id: dict(sem, ...)} — из трёх таблиц карточки (разрыв: 4 колонки; часовые: 5; отбор: 4)."""
    t = tekst()
    odin = t.split("### Разрыв на открытии")[1].split("### Правило I06 на часовых")[0]
    chas = t.split("### Правило I06 на часовых")[1].split("### Отбор бумаг по обороту")[0]
    obo = t.split("### Отбор бумаг по обороту")[1].split("\nФайлы — ")[0]
    okno_obo = int(re.search(r"`otbor\.oborot\.okno` (\d+)", obo).group(1))
    r = {}
    for ln in odin.split("\n"):
        if re.match(r"^\| AC\d\d \|", ln):
            c = kletki(ln)
            p1, p2 = (chislo(x) for x in c[1].split(" / "))
            assert len(c) == 4 and c[0] not in r, ln
            r[c[0]] = dict(sem="odin", por=(p1, p2), ms=None if c[2] == "нет" else int(c[2]), otn=True if c[3] == "да" else None)
    for ln in chas.split("\n"):
        if re.match(r"^\| AC\d\d \|", ln):
            c = kletki(ln)
            assert len(c) == 5 and c[0] not in r, ln
            r[c[0]] = dict(sem="chas", tf=c[1], okno=int(c[2]), porog=chislo(c[3]), max_bar=int(c[4]))
    for ln in obo.split("\n"):
        if re.match(r"^\| AC\d\d \|", ln):
            c = kletki(ln)
            assert len(c) == 4 and c[0] not in r, ln
            r[c[0]] = dict(sem="oborot", baza="I06" if "I06" in c[1] else "X11" if "X11" in c[1] else "?",
                           ob={"okno": okno_obo, "n": int(c[2]), "storona": c[3].strip("`")})
    return r


def zag(hid, papka=VAR):
    return json.loads((papka / f"{hid}.json").read_text(encoding="utf-8"))


def razryv(s1, row):
    return {"tf_signala": "10m", "tf_vhoda": "10m", "sessii": "osnovnaya", "napravleniya": "obe",
            "razryv_otkr": {"sila": "z" if s1 else "polosa_razryva", "okno": 20 if s1 else 60, "porog": row["por"][0 if s1 else 1],
                            "maks": None, "stop": None, "cel": 0.5, "vyhod_vremya": None, "maks_signalov": row["ms"],
                            "otnositelno_indeksa": None, "otn_10": row["otn"]},
            "trend": {"rezhim": "net"}, "vyhod": {"srednyaya": {"tip": "net"}, "atr_okno": 14, "pauza": 0},
            "parametry": {"rezhim": "postoyannye"}}


def ozhidanie(row, sid):
    """Набор правил S1 или S2 по строке таблицы карточки, общим условиям раздела и файлам I06 / X11."""
    s1 = sid == "S1"
    if row["sem"] == "odin":
        return razryv(s1, row)
    if row["sem"] == "chas":
        i = zag("I06")[sid]
        r = {k: copy.deepcopy(i[k]) for k in TOP}
        r["tf_signala"] = r["tf_vhoda"] = row["tf"]
        r["vhod"] = {"okno": row["okno"], "porog": row["porog"], "razvorot": False, "baza": "otnositelno_indeksa"}
        r["vyhod"]["max_bar"] = row["max_bar"]
        r["parametry"] = {"rezhim": "postoyannye"}
        return r
    b = zag(row["baza"])[sid]                                                   # поля базы — из её файла, не из таблицы
    r = {k: copy.deepcopy(v) for k, v in b.items()}
    r["otbor"] = dict(oborot=dict(row["ob"]))
    return r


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
    if hid not in op or "`den = osnovnaya`" not in op or SEM[row["sem"]] not in op or (row.get("baza") and row["baza"] not in op):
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
    """Варианты кругов после 25-го — по спискам KARTOCHKA_N.json с N > 25 (новый круг тест не роняет)."""
    return {h for f in VAR.glob("KARTOCHKA_*.json") if int(f.stem.split("_")[1]) > 25
            for h in json.loads(f.read_text(encoding="utf-8"))["varianty"]}


def prezhnie_json():
    pozdnie = pozdnie_varianty()
    return [p for p in VAR.glob("*.json") if not p.stem.startswith("KARTOCHKA") and p.stem not in IDS and p.stem not in pozdnie
            and "sborka" not in json.loads(p.read_text(encoding="utf-8"))]


def test_tablicy_12_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = tekst()
    assert "Попытки № 849–872 (12 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 849" in t and '"bez_luchshih_dnej": 3' in t
    assert [rows[h]["sem"] for h in IDS] == ["odin"] * 4 + ["chas"] * 4 + ["oborot"] * 4
    assert [rows[h]["por"] for h in IDS[:4]] == [(2.0, 4.0)] * 3 + [(2.5, 5.0)]
    assert [rows[h]["ms"] for h in IDS[:4]] == [5, None, 5, None] and [rows[h]["otn"] for h in IDS[:4]] == [None, True, True, True]
    assert [(rows[h]["tf"], rows[h]["okno"], rows[h]["porog"], rows[h]["max_bar"]) for h in IDS[4:8]] == [
        ("1h", 50, 2.0, 9), ("1h", 100, 2.5, 18), ("4h", 50, 2.0, 6), ("4h", 30, 2.5, 6)]
    assert [rows[h]["baza"] for h in IDS[8:]] == ["I06", "I06", "X11", "X11"]
    assert [(rows[h]["ob"]["okno"], rows[h]["ob"]["n"], rows[h]["ob"]["storona"]) for h in IDS[8:]] == [
        (250, 8, "verh"), (250, 9, "niz"), (250, 8, "verh"), (250, 9, "niz")]
    assert "`razryv_otkr_odin`" in t and "`i06_chas`" in t and "`otbor_oborot`" in t


@pytest.mark.parametrize("hid", IDS)
def test_ac_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid,baza", [("AC09", "I06"), ("AC10", "I06"), ("AC11", "X11"), ("AC12", "X11")])
def test_na_baze_pole_v_pole(hid, baza):
    j, b = zag(hid), zag(baza)
    for sid in ("S1", "S2"):
        for k in b[sid]:
            assert j[sid][k] == b[sid][k], (hid, sid, k)
        assert set(j[sid]) - set(b[sid]) == {"otbor"}, (hid, sid)
        assert list(j[sid]["otbor"]) == ["oborot"]
    assert j["S1"]["otbor"] == j["S2"]["otbor"]


@pytest.mark.parametrize("hid", IDS[4:8])
def test_chasovye_kak_i06_krome_tf_vhoda_max_bar(hid):
    j, i = zag(hid), zag("I06")
    for sid in ("S1", "S2"):
        for k in ("sessii", "napravleniya", "trend", "rynok", "parametry"):
            assert j[sid][k] == i[sid][k], (hid, sid, k)
        assert j[sid]["vhod"]["baza"] == "otnositelno_indeksa" and j[sid]["vhod"]["razvorot"] is False
        assert {k: v for k, v in j[sid]["vyhod"].items() if k != "max_bar"} == {k: v for k, v in i[sid]["vyhod"].items() if k != "max_bar"}
        assert "otbor" not in j[sid]


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True and v.S1.sessii == v.S2.sessii == "osnovnaya"
    i = IDS.index(hid)
    tf = "10m" if i < 4 or i >= 10 else ("1h" if i < 6 else "4h" if i < 8 else "1d")
    assert v.S1.tf_signala == v.S2.tf_signala == v.S1.tf_vhoda == v.S2.tf_vhoda == tf
    if i < 4 or i >= 10:
        assert (v.S1.razryv_otkr.sila, v.S2.razryv_otkr.sila) == ("z", "polosa_razryva")
    else:
        assert v.S1.razryv_otkr is None and v.S1.vhod.baza == v.S2.vhod.baza == "otnositelno_indeksa"


def test_osobye_stroki_po_tekstu_karty():
    z = lambda h: variant.zagruzit(VAR / f"{h}.json")
    for h in IDS[:4]:
        a, b = z(h).S1.razryv_otkr, z(h).S2.razryv_otkr
        assert (a.okno, b.okno) == (20, 60) and (a.sila, b.sila) == ("z", "polosa_razryva") and a.cel == b.cel == 0.5, h
        assert a.vyhod_vremya is None and b.vyhod_vremya is None and a.maks is None and b.maks is None, h
        assert a.stop is None and b.stop is None and a.otnositelno_indeksa is None and b.otnositelno_indeksa is None, h
        assert z(h).S1.napravleniya == z(h).S2.napravleniya == "obe", h
        assert a.maks_signalov == b.maks_signalov and a.otn_10 == b.otn_10, h
    assert [z(h).S1.razryv_otkr.maks_signalov for h in IDS[:4]] == [5, None, 5, None]
    assert [z(h).S2.razryv_otkr.otn_10 for h in IDS[:4]] == [None, True, True, True]
    assert [(z(h).S1.razryv_otkr.porog, z(h).S2.razryv_otkr.porog) for h in IDS[:4]] == [(2.0, 4.0)] * 3 + [(2.5, 5.0)]
    for h, tf, okno, porog, mb in (("AC05", "1h", 50, 2.0, 9), ("AC06", "1h", 100, 2.5, 18), ("AC07", "4h", 50, 2.0, 6), ("AC08", "4h", 30, 2.5, 6)):
        a, b = z(h).S1, z(h).S2
        assert a.tf_signala == b.tf_vhoda == tf and a.napravleniya == b.napravleniya == "dlinnye"
        assert (a.vhod.okno, a.vhod.porog, b.vhod.okno, b.vhod.porog) == (okno, porog, okno, porog) and a.vhod.razvorot is False
        assert a.vyhod.max_bar == b.vyhod.max_bar == mb and a.vyhod.pauza == b.vyhod.pauza == 0 and a.vyhod.atr_okno == 14
        assert a.vyhod.srednyaya.tip == "z" and a.vyhod.srednyaya.z == 0.5 and b.vyhod.srednyaya.tip == "peresechenie"
        assert (a.trend.rezhim, a.trend.tf, a.trend.okno) == ("po_trendu", "1d", 200) and (a.rynok.rezhim, a.rynok.tf, a.rynok.okno) == ("vyshe", "1d", 200)
    for h, n, st in (("AC09", 8, "verh"), ("AC10", 9, "niz"), ("AC11", 8, "verh"), ("AC12", 9, "niz")):
        for s in (z(h).S1, z(h).S2):
            assert (s.otbor.oborot.okno, s.otbor.oborot.n, s.otbor.oborot.storona) == (250, n, st), h
    assert all(z(h).S1.otbor.oborot is None for h in IDS[:8])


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


def test_spisok_i_klyuchi_kartochki_kruga_25():
    k = json.loads((VAR / "KARTOCHKA_25.json").read_text(encoding="utf-8"))
    assert k == {"karta": 25, "varianty": IDS, "popytka_nachalo": 849, "opredelenie": "s_dividendami", "shkala": "kalendarnaya",
                 "bez_luchshih_dnej": 3}
    assert len(k["varianty"]) == 12 and sorted(p.stem for p in VAR.glob("AC[0-9][0-9].json")) == IDS


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_25_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(284, 284 + len(nomera))) and len(nomera) >= 10
    for tema in ("maks_signalov", "`otn_10`", "`otbor.oborot`", "`polosa_razryva`", "`cel`", "`okno`", "`vyhod_vremya = null`", "`obe`",
                 "10m", "1d", "`1h`", "`4h`", "`peresechenie`", "`max_bar`", "`i06_chas`", "`otbor_oborot`", "Р1–Р283", "849", "K38",
                 "sessii = osnovnaya", "den = osnovnaya", "bez_luchshih_dnej", "`null`", "`dlinnye`", "I06", "X11", "`razryv_otkr_odin`"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    s = lambda sid, blok_, k, v: (lambda m: m[sid][blok_].__setitem__(k, v))
    top = lambda sid, k, v: (lambda m: m[sid].__setitem__(k, v))
    ob = lambda sid, **kw: (lambda m: m[sid]["otbor"]["oborot"].update(kw))
    cases = [
        ("AC01", s("S1", "razryv_otkr", "maks_signalov", None), ["S1"]), ("AC01", s("S2", "razryv_otkr", "maks_signalov", 3), ["S2"]),
        ("AC02", s("S1", "razryv_otkr", "maks_signalov", 5), ["S1"]), ("AC03", s("S2", "razryv_otkr", "maks_signalov", None), ["S2"]),
        ("AC01", s("S1", "razryv_otkr", "otn_10", True), ["S1"]), ("AC02", s("S2", "razryv_otkr", "otn_10", None), ["S2"]),
        ("AC04", s("S1", "razryv_otkr", "otn_10", None), ["S1"]), ("AC03", s("S2", "razryv_otkr", "otnositelno_indeksa", True), ["S2"]),
        ("AC01", s("S1", "razryv_otkr", "maks", 6.0), ["S1"]), ("AC02", s("S2", "razryv_otkr", "stop", 1.0), ["S2"]),
        ("AC01", s("S1", "razryv_otkr", "sila", "polosa_razryva"), ["S1"]), ("AC01", s("S2", "razryv_otkr", "sila", "z"), ["S2"]),
        ("AC01", s("S1", "razryv_otkr", "okno", 60), ["S1"]), ("AC01", s("S2", "razryv_otkr", "okno", 20), ["S2"]),
        ("AC01", s("S1", "razryv_otkr", "porog", 2.5), ["S1"]), ("AC04", s("S2", "razryv_otkr", "porog", 4.0), ["S2"]),
        ("AC01", s("S1", "razryv_otkr", "cel", None), ["S1"]), ("AC01", s("S2", "razryv_otkr", "cel", 1.0), ["S2"]),
        ("AC01", s("S1", "razryv_otkr", "vyhod_vremya", "15:50"), ["S1"]),
        ("AC01", top("S1", "napravleniya", "dlinnye"), ["S1"]), ("AC01", top("S2", "napravleniya", "korotkie"), ["S2"]),
        ("AC01", top("S1", "trend", {**TREND200}), ["S1"]), ("AC01", top("S2", "tf_signala", "1d"), ["S2"]),
        ("AC01", top("S1", "sessii", "vse"), ["S1"]), ("AC01", top("S1", "otbor", {"oborot": {"okno": 250, "n": 8, "storona": "verh"}}), ["S1"]),
        ("AC05", top("S1", "tf_signala", "4h"), ["S1"]), ("AC05", top("S2", "tf_vhoda", "4h"), ["S2"]),
        ("AC07", top("S1", "tf_vhoda", "1h"), ["S1"]), ("AC08", top("S2", "tf_signala", "1d"), ["S2"]),
        ("AC05", s("S1", "vhod", "okno", 100), ["S1"]), ("AC06", s("S2", "vhod", "porog", 2.0), ["S2"]),
        ("AC07", s("S1", "vhod", "porog", 2.5), ["S1"]), ("AC08", s("S2", "vhod", "okno", 50), ["S2"]),
        ("AC05", s("S1", "vhod", "baza", "cena"), ["S1"]), ("AC05", s("S2", "vhod", "razvorot", True), ["S2"]),
        ("AC05", s("S1", "vyhod", "max_bar", 5), ["S1"]), ("AC06", s("S2", "vyhod", "max_bar", 9), ["S2"]),
        ("AC07", s("S1", "vyhod", "max_bar", 12), ["S1"]), ("AC08", s("S2", "vyhod", "max_bar", 5), ["S2"]),
        ("AC05", s("S2", "vyhod", "pauza", 1), ["S2"]),
        ("AC05", s("S1", "vyhod", "srednyaya", {"tip": "peresechenie"}), ["S1"]), ("AC06", s("S2", "vyhod", "srednyaya", {"tip": "z", "z": 0.5}), ["S2"]),
        ("AC05", top("S1", "napravleniya", "obe"), ["S1"]), ("AC05", top("S1", "trend", {"rezhim": "net"}), ["S1"]),
        ("AC05", lambda m: m["S1"].pop("rynok"), ["S1"]), ("AC06", s("S2", "rynok", "okno", 100), ["S2"]),
        ("AC07", s("S1", "trend", "okno", 100), ["S1"]), ("AC05", top("S1", "otbor", {"oborot": {"okno": 250, "n": 8, "storona": "verh"}}), ["S1"]),
        ("AC09", ob("S1", n=9), ["S1"]), ("AC09", ob("S2", storona="niz"), ["S2"]), ("AC09", ob("S1", okno=120), ["S1"]),
        ("AC10", ob("S1", n=8), ["S1"]), ("AC10", ob("S2", storona="verh"), ["S2"]), ("AC10", ob("S2", okno=500), ["S2"]),
        ("AC11", ob("S1", n=9), ["S1"]), ("AC11", ob("S2", storona="niz"), ["S2"]), ("AC11", ob("S1", okno=120), ["S1"]),
        ("AC12", ob("S1", n=8), ["S1"]), ("AC12", ob("S2", storona="verh"), ["S2"]), ("AC12", ob("S2", okno=500), ["S2"]),
        ("AC09", lambda m: m["S1"].pop("otbor"), ["S1"]), ("AC12", lambda m: m["S2"].pop("otbor"), ["S2"]),
        ("AC09", s("S1", "vhod", "okno", 20), ["S1"]), ("AC10", s("S2", "trend", "okno", 100), ["S2"]),
        ("AC10", s("S1", "vyhod", "max_bar", 3), ["S1"]), ("AC09", top("S2", "napravleniya", "obe"), ["S2"]),
        ("AC09", s("S1", "rynok", "okno", 100), ["S1"]), ("AC10", s("S2", "vhod", "baza", "cena"), ["S2"]),
        ("AC11", s("S1", "razryv_otkr", "porog", 2.5), ["S1"]), ("AC12", s("S2", "razryv_otkr", "okno", 20), ["S2"]),
        ("AC11", s("S1", "razryv_otkr", "cel", 0.25), ["S1"]), ("AC12", s("S2", "razryv_otkr", "maks_signalov", 5), ["S2"]),
        ("AC11", s("S2", "razryv_otkr", "otn_10", True), ["S2"]), ("AC12", s("S1", "razryv_otkr", "sila", "polosa_razryva"), ["S1"]),
        ("AC11", top("S1", "napravleniya", "dlinnye"), ["S1"]), ("AC12", top("S2", "trend", {**TREND200}), ["S2"]),
        ("AC01", lambda m: m.__setitem__("den", "fajl"), ["den"]), ("AC01", lambda m: m.__setitem__("dividendy", False), ["dividendy"]),
        ("AC01", lambda m: m.__setitem__("semejstvo", "i06_chas"), ["semejstvo"]), ("AC05", lambda m: m.__setitem__("semejstvo", "indeks"), ["semejstvo"]),
        ("AC09", lambda m: m.__setitem__("semejstvo", "razryv_otkr_odin"), ["semejstvo"]),
        ("AC01", lambda m: m.__setitem__("ogovorka", OGOV["chas"]), ["ogovorka"]),
        ("AC01", lambda m: m.__setitem__("id", "AC02"), ["id"]), ("AC01", lambda m: m.__setitem__("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    assert sverit("AC01", zag("AC02"), rows) != []                                    # карточка другого варианта
    assert zag("AC09")["S1"]["otbor"] == {"oborot": {"okno": 250, "n": 8, "storona": "verh"}}
    assert zag("AC12")["S2"]["otbor"] == {"oborot": {"okno": 250, "n": 9, "storona": "niz"}}
