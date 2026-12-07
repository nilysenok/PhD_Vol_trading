"""K15-28, круг 28: 12 карточек `varianty/AF01.json … AF12.json` равны таблицам `KARTOCHKA_28.md`; все 12 читаются загрузчиком движка
(K42: `sila = polosa_doh`, `podtverzhdenie`, `sila = z` у S2); S1 AF01–AF08 тождественна S1 AC01; хэши различны; толкования Р315… записаны.
Ожидание строится из текста карточки (разбор трёх таблиц), не из JSON кругов; AC01 берётся из файла только в тесте «тождественна».
Счёта нет: только `variant.zagruzit`, `variant.hesh`. Мутанты: подмена sila, okno, porog, cel, vyhod_vremya, maks_signalov, podtverzhdenie
(значение, место, отсутствие), семейства, den, dividendy, лишний ключ — ловятся."""
import copy
import dataclasses
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_28.md"
VAR = DOC / "varianty"
IDS = [f"AF{i:02d}" for i in range(1, 13)]
SEM = {"vyhod": "razryv_z_vyhod", "doh": "razryv_polosa_doh", "podtv": "razryv_podtverzhdenie"}
OGOV = {"vyhod": "вариант одиночного разрыва с другим выходом S2: см. оговорку KARTOCHKA_28",
        "doh": "вариант полосы по дневным доходностям: см. оговорку KARTOCHKA_28",
        "podtv": "вариант разрыва с подтверждением входа: см. оговорку KARTOCHKA_28"}


def tekst():
    return KARTA.read_text(encoding="utf-8")


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", "."))


def tablicy():
    """{id: dict(sem, ...)} — из трёх таблиц карточки (выход: 4 колонки; доходности: 3; подтверждение: 4)."""
    t = tekst()
    a = t.split("### Тот же вход, другой выход")[1].split("### Полоса по дневным доходностям")[0]
    b = t.split("### Полоса по дневным доходностям")[1].split("### Вход с подтверждением")[0]
    c = t.split("### Вход с подтверждением")[1].split("\nФайлы — ")[0]
    r = {}
    for sem, blk in (("vyhod", a), ("doh", b), ("podtv", c)):
        for ln in blk.split("\n"):
            if re.match(r"^\| AF\d\d \|", ln):
                k = kletki(ln)
                assert len(k) == (3 if sem == "doh" else 4) and k[0] not in r, ln
                if sem == "vyhod":
                    r[k[0]] = dict(sem=sem, okno=int(k[1]), cel=chislo(k[2]), vv=None if k[3] == "нет" else k[3])
                elif sem == "doh":
                    r[k[0]] = dict(sem=sem, okno=int(k[1]), por=chislo(k[2]))
                else:
                    p1, p2 = (chislo(x) for x in k[1].split("/"))
                    r[k[0]] = dict(sem=sem, p1=p1, p2=p2, cel=chislo(k[2]), ms=int(k[3]))
    return r


def zag(hid, papka=VAR):
    return json.loads((papka / f"{hid}.json").read_text(encoding="utf-8"))


def razryv(sila, okno, porog, cel, vv=None, ms=5, podtv=False):
    ro = {"sila": sila, "okno": okno, "porog": porog, "maks": None, "stop": None, "cel": cel, "vyhod_vremya": vv,
          "maks_signalov": ms, "otnositelno_indeksa": None, "otn_10": None}
    if podtv:
        ro["podtverzhdenie"] = True
    return {"tf_signala": "10m", "tf_vhoda": "10m", "sessii": "osnovnaya", "napravleniya": "obe", "razryv_otkr": ro,
            "trend": {"rezhim": "net"}, "vyhod": {"srednyaya": {"tip": "net"}, "atr_okno": 14, "pauza": 0},
            "parametry": {"rezhim": "postoyannye"}}


def ozhidanie(row, sid):
    """Набор правил S1 или S2 по строке таблицы карточки и общим условиям («Общее», S1 как AC01)."""
    s1 = sid == "S1"
    if row["sem"] == "podtv":
        return razryv("z" if s1 else "polosa_doh", 20, row["p1"] if s1 else row["p2"], row["cel"], None, row["ms"], True)
    if s1:
        return razryv("z", 20, 2.0, 0.5)
    if row["sem"] == "vyhod":
        return razryv("z", row["okno"], 2.0, row["cel"], row["vv"])
    return razryv("polosa_doh", row["okno"], row["por"], 0.5)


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
    if set(j) - {"id", "opisanie", "semejstvo", "ogovorka", "dividendy", "den", "S1", "S2"}:
        bad.append("lishnee")
    return bad


def pozdnie_varianty():
    """Варианты кругов после 28-го — по спискам KARTOCHKA_N.json с N > 28 (новый круг тест не роняет)."""
    return {h for f in VAR.glob("KARTOCHKA_*.json") if int(f.stem.split("_")[1]) > 28
            for h in json.loads(f.read_text(encoding="utf-8"))["varianty"]}


def prezhnie_json():
    pozdnie = pozdnie_varianty()
    return [p for p in VAR.glob("*.json") if not p.stem.startswith("KARTOCHKA") and p.stem not in IDS and p.stem not in pozdnie
            and "sborka" not in json.loads(p.read_text(encoding="utf-8"))]


def test_tablicy_12_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = tekst()
    assert "Попытки № 921–944 (12 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 921" in t and '"bez_luchshih_dnej": 3' in t
    assert [rows[h]["sem"] for h in IDS] == ["vyhod"] * 4 + ["doh"] * 4 + ["podtv"] * 4
    assert [(rows[h]["okno"], rows[h]["cel"], rows[h]["vv"]) for h in IDS[:4]] == [
        (20, 1.0, None), (20, 0.5, "12:00"), (20, 1.0, "14:00"), (60, 0.5, None)]
    assert [(rows[h]["okno"], rows[h]["por"]) for h in IDS[4:8]] == [(20, 2.0), (20, 2.5), (60, 2.0), (60, 2.5)]
    assert [(rows[h]["p1"], rows[h]["p2"], rows[h]["cel"], rows[h]["ms"]) for h in IDS[8:]] == [
        (2.0, 2.0, 0.5, 5), (1.5, 1.5, 0.5, 5), (2.0, 2.0, 1.0, 5), (1.5, 1.5, 0.5, 3)]
    assert all(f"`{s}`" in t for s in SEM.values())


@pytest.mark.parametrize("hid", IDS)
def test_af_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS[:8])
def test_s1_af01_af08_tozhdestvenna_ac01(hid):
    assert zag(hid)["S1"] == zag("AC01")["S1"]
    assert "podtverzhdenie" not in zag(hid)["S1"]["razryv_otkr"] and "podtverzhdenie" not in zag(hid)["S2"]["razryv_otkr"]


@pytest.mark.parametrize("hid", IDS[8:])
def test_podtverzhdenie_u_obeih_i_tolko_ono_otlichaet_ot_bez(hid):
    j = zag(hid)
    assert j["S1"]["razryv_otkr"]["podtverzhdenie"] is True and j["S2"]["razryv_otkr"]["podtverzhdenie"] is True
    for s in ("S1", "S2"):
        assert j[s]["razryv_otkr"]["maks_signalov"] == (3 if hid == "AF12" else 5)
    assert j["S1"]["razryv_otkr"]["cel"] == j["S2"]["razryv_otkr"]["cel"]


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True and v.S1.sessii == v.S2.sessii == "osnovnaya"
    assert v.S1.tf_signala == v.S2.tf_vhoda == "10m" and v.S1.ves is None and v.S2.ves is None
    i = IDS.index(hid)
    assert v.S1.razryv_otkr.sila == "z"
    assert v.S2.razryv_otkr.sila == ("z" if i < 4 else "polosa_doh")
    assert bool(v.S1.razryv_otkr.podtverzhdenie) is (i >= 8) and bool(v.S2.razryv_otkr.podtverzhdenie) is (i >= 8)


def test_osobye_stroki_po_tekstu_karty():
    z = lambda h: variant.zagruzit(VAR / f"{h}.json").S2.razryv_otkr
    assert (z("AF01").cel, z("AF01").vyhod_vremya, z("AF01").okno) == (1.0, None, 20)
    assert (z("AF02").cel, z("AF02").vyhod_vremya) == (0.5, "12:00")
    assert (z("AF03").cel, z("AF03").vyhod_vremya) == (1.0, "14:00")
    assert (z("AF04").okno, z("AF04").cel, z("AF04").vyhod_vremya) == (60, 0.5, None)
    for h, okno, porog in (("AF05", 20, 2.0), ("AF06", 20, 2.5), ("AF07", 60, 2.0), ("AF08", 60, 2.5)):
        b = z(h)
        assert (b.okno, b.porog, b.cel, b.maks_signalov, b.vyhod_vremya) == (okno, porog, 0.5, 5, None), h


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
    novye = [blok(variant.zagruzit(VAR / f"{hid}.json")) for hid in IDS]
    for hid, b in zip(IDS, novye):
        sovpali = sorted(k for k, p in prezhnie.items() if p == b)
        assert sovpali == [], (hid, sovpali)
    assert all(novye[i] != novye[j] for i in range(12) for j in range(i))
    assert all(n[2] != n[3] for n in novye)


def test_spisok_i_klyuchi_kartochki_kruga_28():
    k = json.loads((VAR / "KARTOCHKA_28.json").read_text(encoding="utf-8"))
    assert k == {"karta": 28, "varianty": IDS, "popytka_nachalo": 921, "opredelenie": "s_dividendami", "shkala": "kalendarnaya",
                 "bez_luchshih_dnej": 3}
    assert len(k["varianty"]) == 12 and sorted(p.stem for p in VAR.glob("AF[0-9][0-9].json")) == IDS


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_28_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(315, 315 + len(nomera))) and len(nomera) >= 8
    for tema in ("sila = polosa_doh", "podtverzhdenie: true", "обеих", "`razryv_z_vyhod`", "`razryv_polosa_doh`", "`razryv_podtverzhdenie`",
                 "`razryv_otkr`", "Р1–Р314", "921", "K42", "sessii = osnovnaya", "den = osnovnaya", "bez_luchshih_dnej", "`null`",
                 "AC01", "12:00", "14:00", "Строгие"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    s = lambda sid, k, v: (lambda m: m[sid]["razryv_otkr"].__setitem__(k, v))
    top = lambda k, v: (lambda m: m.__setitem__(k, v))
    cases = [
        ("AF01", s("S2", "sila", "polosa_doh"), ["S2"]), ("AF05", s("S2", "sila", "z"), ["S2"]),
        ("AF01", s("S1", "sila", "polosa_doh"), ["S1"]), ("AF09", s("S2", "sila", "z"), ["S2"]),
        ("AF01", s("S2", "okno", 60), ["S2"]), ("AF04", s("S2", "okno", 20), ["S2"]), ("AF07", s("S2", "okno", 20), ["S2"]),
        ("AF05", s("S1", "okno", 60), ["S1"]), ("AF09", s("S2", "okno", 60), ["S2"]),
        ("AF06", s("S2", "porog", 2.0), ["S2"]), ("AF08", s("S2", "porog", 2.0), ["S2"]), ("AF05", s("S2", "porog", 2.5), ["S2"]),
        ("AF01", s("S2", "porog", 2.5), ["S2"]), ("AF10", s("S2", "porog", 2.0), ["S2"]), ("AF10", s("S1", "porog", 2.0), ["S1"]),
        ("AF09", s("S1", "porog", 1.5), ["S1"]), ("AF01", s("S1", "porog", 2.5), ["S1"]),
        ("AF01", s("S2", "cel", 0.5), ["S2"]), ("AF02", s("S2", "cel", 1.0), ["S2"]), ("AF05", s("S2", "cel", 1.0), ["S2"]),
        ("AF11", s("S2", "cel", 0.5), ["S2"]), ("AF11", s("S1", "cel", 0.5), ["S1"]), ("AF09", s("S1", "cel", 1.0), ["S1"]),
        ("AF01", s("S1", "cel", 1.0), ["S1"]),
        ("AF02", s("S2", "vyhod_vremya", "14:00"), ["S2"]), ("AF03", s("S2", "vyhod_vremya", "12:00"), ["S2"]),
        ("AF02", s("S2", "vyhod_vremya", None), ["S2"]), ("AF01", s("S2", "vyhod_vremya", "12:00"), ["S2"]),
        ("AF01", s("S1", "vyhod_vremya", "12:00"), ["S1"]),
        ("AF01", s("S2", "maks_signalov", 3), ["S2"]), ("AF12", s("S2", "maks_signalov", 5), ["S2"]),
        ("AF12", s("S1", "maks_signalov", 5), ["S1"]), ("AF09", s("S1", "maks_signalov", 3), ["S1"]),
        ("AF09", s("S2", "podtverzhdenie", None), ["S2"]), ("AF09", s("S1", "podtverzhdenie", False), ["S1"]),
        ("AF09", lambda m: m["S1"]["razryv_otkr"].pop("podtverzhdenie"), ["S1"]),
        ("AF12", lambda m: m["S2"]["razryv_otkr"].pop("podtverzhdenie"), ["S2"]),
        ("AF01", s("S1", "podtverzhdenie", True), ["S1"]), ("AF05", s("S2", "podtverzhdenie", True), ["S2"]),
        ("AF01", s("S2", "maks", 6.0), ["S2"]), ("AF05", s("S1", "stop", 1.0), ["S1"]), ("AF06", s("S2", "otn_10", True), ["S2"]),
        ("AF05", s("S2", "otnositelno_indeksa", True), ["S2"]),
        ("AF01", lambda m: m["S2"].__setitem__("napravleniya", "dlinnye"), ["S2"]),
        ("AF05", lambda m: m["S1"].__setitem__("tf_signala", "1d"), ["S1"]),
        ("AF09", lambda m: m["S2"].__setitem__("trend", {"rezhim": "po_trendu"}), ["S2"]),
        ("AF01", lambda m: m["S2"].pop("razryv_otkr"), ["S2"]),
        ("AF01", top("den", "fajl"), ["den"]), ("AF01", top("dividendy", False), ["dividendy"]),
        ("AF01", top("semejstvo", "razryv_polosa_doh"), ["semejstvo"]), ("AF05", top("semejstvo", "razryv_z_vyhod"), ["semejstvo"]),
        ("AF09", top("semejstvo", "razryv_polosa_doh"), ["semejstvo"]),
        ("AF01", top("ogovorka", OGOV["doh"]), ["ogovorka"]), ("AF01", top("id", "AF02"), ["id"]),
        ("AF01", top("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    assert sverit("AF01", zag("AF02"), rows) != []                                    # карточка другого варианта
    assert zag("AF09")["S2"]["razryv_otkr"]["podtverzhdenie"] is True and "podtverzhdenie" not in zag("AF05")["S2"]["razryv_otkr"]
