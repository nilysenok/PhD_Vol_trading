"""K15-18a, круг 18: 10 карточек `varianty/U01.json … U10.json` равны таблице и разделу «Общие» `KARTOCHKA_18.md`; все 10 вариантов читаются
загрузчиком движка (K28: блок `razryv_otkr`); список и два ключа карточки круга; толкования Р207… записаны; вариант целиком (пара S1+S2, без id,
описания, семейства, оговорки) не повторяет ни один прежний вариант (параллельный круг 16 — R*, повтором не считается). Совпадение одного S1
с прежним вариантом (U01, U02, U03, U05 = S1 у T03) повтором не считается — проверяется отдельно.
Ожидание строится из текста карточки (разбор таблицы), не из JSON. Счёта нет: только `variant.zagruzit`, `variant.hesh`.
Мутанты: подмена sila, порога, окна, cel, vyhod_vremya, направлений, рынка, тренда, ТФ, сессии, max_bar, выхода-средней, семейства, den, dividendy,
лишний ключ — ловятся."""
import copy
import dataclasses
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_18.md"
VAR = DOC / "varianty"
IDS = [f"U{i:02d}" for i in range(1, 11)]
OGOV = "вариант разрыва на открытии: см. оговорку KARTOCHKA_18"
SVOI = ("U", "KARTOCHKA", "R")                                                         # свои и параллельный круг 16
CEL = {"U10": 1.0}


def tekst():
    return KARTA.read_text(encoding="utf-8")


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", "."))


def tablicy():
    """{id: dict(...)} — из таблицы раздела «Варианты» карточки."""
    razdel = tekst().split("\n## Варианты\n")[1].split("\n## Шаги")[0]
    r = {}
    for ln in razdel.split("\n"):
        if not re.match(r"^\| U\d\d \|", ln):
            continue
        c = kletki(ln)
        assert len(c) == 7 and c[0] not in r, ln
        vyh = c[5]
        cel = re.search(r"`cel` (\d+(?:,\d+)?)", vyh)
        vr = re.search(r"`vyhod_vremya` `(\d\d:\d\d)`", vyh)
        if vr is None and vyh.startswith("12:00"):
            vr = ["", "11:50"]                                                         # «12:00» = бар 11:50 (Р213)
        assert c[1] in ("обе", "длинные"), ln
        r[c[0]] = dict(nap="obe" if c[1] == "обе" else "dlinnye", z=chislo(c[2]), okno2=int(c[3]), k=chislo(c[4]),
                       cel=chislo(cel[1]) if cel else None, vr=vr[1] if vr else None, sem=re.search(r"`(\w+)`", c[6])[1])
    return r


def ozhidanie(row, sila):
    """Набор правил S1 (`z`, окно 20) или S2 (`polosa`, окно из таблицы): 10m/10m, основная сессия, выход net, тренд — нет."""
    s1 = sila == "z"
    ro = {"sila": sila, "okno": 20 if s1 else row["okno2"], "porog": row["z"] if s1 else row["k"], "cel": row["cel"],
          "vyhod_vremya": row["vr"]}
    return {"tf_signala": "10m", "tf_vhoda": "10m", "sessii": "osnovnaya", "napravleniya": row["nap"], "razryv_otkr": ro,
            "trend": {"rezhim": "net"}, "vyhod": {"srednyaya": {"tip": "net"}, "atr_okno": 14, "pauza": 0},
            "parametry": {"rezhim": "postoyannye"}}


def zag(hid, papka=VAR):
    return json.loads((papka / f"{hid}.json").read_text(encoding="utf-8"))


def sverit(hid, j, rows):
    """Список расхождений карточки j (dict) с ожиданием из таблицы карточки. Пусто — равна."""
    row, bad = rows[hid], []
    if j.get("id") != hid:
        bad.append("id")
    if j.get("semejstvo") != row["sem"]:
        bad.append("semejstvo")
    if j.get("ogovorka") != OGOV:
        bad.append("ogovorka")
    op = j.get("opisanie", "")
    if hid not in op or "`den = osnovnaya`" not in op or row["sem"] not in op:
        bad.append("opisanie")
    if j.get("den") != "osnovnaya":
        bad.append("den")
    if j.get("dividendy") is not True:
        bad.append("dividendy")
    if j.get("S1") != ozhidanie(row, "z"):
        bad.append("S1")
    if j.get("S2") != ozhidanie(row, "polosa"):
        bad.append("S2")
    if set(j) - {"id", "opisanie", "semejstvo", "ogovorka", "dividendy", "den", "S1", "S2"}:
        bad.append("lishnee")
    return bad


def test_tablica_10_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = tekst()
    assert "Попытки № 701–720 (10 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 701" in t
    assert "S1 — `sila = z`, `okno` 20; S2 — `sila = polosa`; стороны — обе; `cel` — нет; выход по закрытию дня; тренд — нет; рынок — нет" in t
    g = lambda k: [rows[h][k] for h in IDS]
    assert g("sem") == ["razr_otkr_obe_kor"] * 7 + ["razr_otkr_dl_kor", "razr_otkr_obe_kor", "razr_otkr_obe_kor_cel"]
    assert g("nap") == ["obe"] * 7 + ["dlinnye", "obe", "obe"]
    assert g("z") == [2.0, 2.0, 2.0, 2.5, 2.0, 2.0, 2.5, 2.0, 2.0, 2.0]
    assert g("okno2") == [5, 10, 10, 5, 5, 5, 10, 5, 5, 5]
    assert g("k") == [2.0, 2.0, 2.5, 2.5, 3.0, 2.0, 2.5, 2.0, 2.0, 2.0]
    assert g("cel") == [None] * 9 + [1.0]
    assert g("vr") == [None] * 5 + ["11:50", "11:50", None, "10:40", None]


@pytest.mark.parametrize("hid", IDS)
def test_u_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True
    assert v.S1.tf_signala == v.S2.tf_signala == v.S1.tf_vhoda == v.S2.tf_vhoda == "10m"
    assert v.S1.sessii == v.S2.sessii == "osnovnaya" and v.S1.ansambl is None
    assert v.S1.razryv_otkr is not None and v.S2.razryv_otkr is not None
    assert v.S1.razryv_otkr.sila == "z" and v.S2.razryv_otkr.sila == "polosa"


def test_osobye_stroki_po_tekstu_karty():
    z = lambda h: variant.zagruzit(VAR / f"{h}.json")
    rows = tablicy()
    for h in IDS:
        r, a, b = rows[h], z(h).S1, z(h).S2
        ra, rb = a.razryv_otkr, b.razryv_otkr
        assert a.napravleniya == b.napravleniya == r["nap"], h
        assert (ra.porog, rb.porog) == (r["z"], r["k"]) and (ra.okno, rb.okno) == (20, r["okno2"]), h
        assert ra.cel == rb.cel == r["cel"] and ra.vyhod_vremya == rb.vyhod_vremya == r["vr"], h
        assert a.vyhod.srednyaya.tip == b.vyhod.srednyaya.tip == "net" and a.vyhod.max_bar is None and b.vyhod.max_bar is None, h
        assert a.trend.rezhim == b.trend.rezhim == "net" and a.rynok.rezhim == b.rynok.rezhim == "net", h
    assert z("U09").S1.razryv_otkr.vyhod_vremya == z("U09").S2.razryv_otkr.vyhod_vremya == "10:40"
    assert z("U06").S2.razryv_otkr.vyhod_vremya == z("U07").S2.razryv_otkr.vyhod_vremya == "11:50"
    assert z("U10").S1.razryv_otkr.cel == z("U10").S2.razryv_otkr.cel == 1.0
    assert all("rynok" not in zag(h)[s] and "vhod" not in zag(h)[s] and "max_bar" not in zag(h)[s]["vyhod"]
               for h in IDS for s in ("S1", "S2"))


def test_heshi_10_razlichny_i_otlichny_ot_prezhnih():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 10, sorted(h.items())
    prezhnie = [p for p in VAR.glob("*.json") if not p.stem.startswith(SVOI) and "sborka" not in json.loads(p.read_text(encoding="utf-8"))]
    chuzhie = {variant.hesh(variant.zagruzit(p)) for p in prezhnie}
    assert len(prezhnie) >= 334 and len(chuzhie) >= 334
    assert not (set(h.values()) & chuzhie)


def blok(v):
    """Правила без id, описания, семейства, оговорки: (den, dividendy, S1, S2) — нормализованно, с умолчаниями загрузчика."""
    return (v.den, v.dividendy, dataclasses.asdict(v.S1), dataclasses.asdict(v.S2))


def test_net_povtorov_prezhnih_pravil_celikom():
    prezhnie = {p.stem: blok(variant.zagruzit(p)) for p in VAR.glob("*.json") if not p.stem.startswith(SVOI) and "sborka" not in json.loads(p.read_text(encoding="utf-8"))}
    assert len(prezhnie) >= 334
    for hid in IDS:
        b = blok(variant.zagruzit(VAR / f"{hid}.json"))
        sovpali = sorted(k for k, p in prezhnie.items() if p == b)
        assert sovpali == [], (hid, sovpali)
    novye = [blok(variant.zagruzit(VAR / f"{hid}.json")) for hid in IDS]
    assert all(novye[i] != novye[j] for i in range(10) for j in range(i))
    assert all(n[2] != n[3] for n in novye)
    q14 = blok(variant.zagruzit(VAR / "Q14.json"))                                    # самопроверка ловушки
    assert [k for k, p in prezhnie.items() if p == q14] == ["Q14"]


def pozdnie_varianty():
    """Варианты кругов после 18-го — по спискам KARTOCHKA_N.json с N > 18 (новый круг тест не роняет)."""
    return {h for f in VAR.glob("KARTOCHKA_*.json") if int(f.stem.split("_")[1]) > 18
            for h in json.loads(f.read_text(encoding="utf-8"))["varianty"]}


def test_s1_sovpadenie_s_prezhnimi_nazvano_v_kartochke():
    """S1 у U01, U02, U03, U05 = S1 у T03 (названо в карточке); S1 у U08 = S1 у T06 (длинные, 2,0, закрытие дня; в карточке не названо —
    записано в Р216 и в отчёте); других совпадений одного S1 с прежними вариантами нет."""
    pozdnie = pozdnie_varianty()
    prezhnie = {p.stem: blok(variant.zagruzit(p))[2] for p in VAR.glob("*.json") if not p.stem.startswith(SVOI) and p.stem not in pozdnie and "sborka" not in json.loads(p.read_text(encoding="utf-8"))}
    sov = {h: sorted(k for k, p in prezhnie.items() if p == blok(variant.zagruzit(VAR / f"{h}.json"))[2]) for h in IDS}
    assert {h: s for h, s in sov.items() if s} == {"U01": ["T03"], "U02": ["T03"], "U03": ["T03"], "U05": ["T03"], "U08": ["T06"]}
    assert "повторяет S1 варианта T03" in tekst()


def test_spisok_i_klyuchi_kartochki_kruga_18():
    k = json.loads((VAR / "KARTOCHKA_18.json").read_text(encoding="utf-8"))
    assert k == {"karta": 18, "varianty": IDS, "popytka_nachalo": 701, "opredelenie": "s_dividendami", "shkala": "kalendarnaya"}
    assert len(k["varianty"]) == 10 and sorted(p.stem for p in VAR.glob("U[0-9][0-9].json")) == IDS


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_18_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(207, 207 + len(nomera))) and len(nomera) >= 10
    for tema in ("razryv_otkr.sila = z", "polosa", "`cel`", "`okno`", "`vyhod_vremya`", "10:40", "11:50", "obe", "dlinnye", "10m",
                 "srednyaya.tip = net", "tf_signala = tf_vhoda = 10m", "Семейства", "Р1–Р206", "701", "K28", "sessii = osnovnaya",
                 "den = osnovnaya", "T03"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    cases = [
        ("U01", lambda m: m["S1"]["razryv_otkr"].__setitem__("porog", 2.5), ["S1"]),
        ("U01", lambda m: m["S2"]["razryv_otkr"].__setitem__("porog", 2.5), ["S2"]),
        ("U05", lambda m: m["S2"]["razryv_otkr"].__setitem__("porog", 2.0), ["S2"]),
        ("U04", lambda m: m["S1"]["razryv_otkr"].__setitem__("porog", 2.0), ["S1"]),
        ("U01", lambda m: m["S1"]["razryv_otkr"].__setitem__("sila", "polosa"), ["S1"]),
        ("U01", lambda m: m["S2"]["razryv_otkr"].__setitem__("sila", "z"), ["S2"]),
        ("U01", lambda m: m["S1"].__setitem__("razryv_otkr", None), ["S1"]),
        ("U01", lambda m: m["S1"]["razryv_otkr"].__setitem__("okno", 5), ["S1"]),
        ("U01", lambda m: m["S2"]["razryv_otkr"].__setitem__("okno", 20), ["S2"]),
        ("U02", lambda m: m["S2"]["razryv_otkr"].__setitem__("okno", 5), ["S2"]),
        ("U07", lambda m: m["S1"]["razryv_otkr"].__setitem__("okno", 10), ["S1"]),
        ("U06", lambda m: m["S1"]["razryv_otkr"].__setitem__("vyhod_vremya", None), ["S1"]),
        ("U06", lambda m: m["S2"]["razryv_otkr"].__setitem__("vyhod_vremya", "12:00"), ["S2"]),
        ("U09", lambda m: m["S2"]["razryv_otkr"].__setitem__("vyhod_vremya", "11:50"), ["S2"]),
        ("U09", lambda m: m["S1"]["razryv_otkr"].__setitem__("vyhod_vremya", "10:50"), ["S1"]),
        ("U01", lambda m: m["S1"]["razryv_otkr"].__setitem__("vyhod_vremya", "11:50"), ["S1"]),
        ("U10", lambda m: m["S1"]["razryv_otkr"].__setitem__("cel", 0.5), ["S1"]),
        ("U10", lambda m: m["S2"]["razryv_otkr"].__setitem__("cel", None), ["S2"]),
        ("U02", lambda m: m["S1"]["razryv_otkr"].__setitem__("cel", 1.0), ["S1"]),
        ("U01", lambda m: m["S1"].__setitem__("napravleniya", "dlinnye"), ["S1"]),
        ("U08", lambda m: m["S2"].__setitem__("napravleniya", "obe"), ["S2"]),
        ("U01", lambda m: m["S2"].__setitem__("rynok", {"rezhim": "vyshe", "tf": "1d", "okno": 200}), ["S2"]),
        ("U02", lambda m: m["S1"].__setitem__("trend", {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False}), ["S1"]),
        ("U01", lambda m: m["S1"].__setitem__("tf_signala", "1d"), ["S1"]),
        ("U01", lambda m: m["S2"].__setitem__("tf_vhoda", "1d"), ["S2"]),
        ("U01", lambda m: m["S1"].__setitem__("sessii", "vse"), ["S1"]),
        ("U01", lambda m: m["S2"]["vyhod"].__setitem__("max_bar", 5), ["S2"]),
        ("U01", lambda m: m["S1"]["vyhod"].__setitem__("srednyaya", {"tip": "peresechenie"}), ["S1"]),
        ("U01", lambda m: m["S2"].__setitem__("vhod", {"okno": 20, "porog": 2.0}), ["S2"]),
        ("U01", lambda m: m.__setitem__("den", "fajl"), ["den"]),
        ("U01", lambda m: m.__setitem__("dividendy", False), ["dividendy"]),
        ("U01", lambda m: m.__setitem__("semejstvo", "razr_otkr_dl_kor"), ["semejstvo"]),
        ("U08", lambda m: m.__setitem__("semejstvo", "razr_otkr_obe_kor"), ["semejstvo"]),
        ("U01", lambda m: m.__setitem__("id", "U02"), ["id"]),
        ("U01", lambda m: m.__setitem__("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    assert sverit("U01", zag("U02"), rows) != []                                       # карточка другого варианта
    assert zag("U01")["S1"]["razryv_otkr"]["okno"] == 20 and zag("U01")["S2"]["razryv_otkr"]["okno"] == 5
