"""K15-17a, круг 17: 12 карточек `varianty/T01.json … T12.json` равны таблице и разделу «Общие» `KARTOCHKA_17.md`; все 12 вариантов читаются
загрузчиком движка (K28: блок `razryv_otkr`); список и два ключа карточки круга; толкования Р196… записаны; блоки S1 и S2 (без id, описания,
семейства, оговорки) не повторяют ни один прежний вариант (варианты соседнего круга 16 — R*, создаваемые параллельно, повтором не считаются).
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
KARTA = DOC / "KARTOCHKA_17.md"
VAR = DOC / "varianty"
IDS = [f"T{i:02d}" for i in range(1, 13)]
OGOV = "вариант разрыва на открытии: см. оговорку KARTOCHKA_17"
SVOI = ("T", "KARTOCHKA", "R")                                                         # свои и параллельный круг 16
RYNOK200 = {"rezhim": "vyshe", "tf": "1d", "okno": 200}


def tekst():
    return KARTA.read_text(encoding="utf-8")


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", "."))


def tablicy():
    """{id: dict(...)} — из таблицы раздела «Варианты» карточки и значений раздела «Общие»."""
    razdel = tekst().split("\n## Варианты\n")[1].split("\n## Шаги")[0]
    r = {}
    for ln in razdel.split("\n"):
        if not re.match(r"^\| T\d\d \|", ln):
            continue
        c = kletki(ln)
        assert len(c) == 7 and c[0] not in r, ln
        vyh, pr = c[4], c[5]
        cel = re.search(r"`cel` (\d+(?:,\d+)?)", vyh)
        vr = re.search(r"`vyhod_vremya` `(\d\d:\d\d)`", vyh)
        okno = re.search(r"`okno` (\d+)", pr)
        assert c[1] in ("обе", "длинные"), ln
        r[c[0]] = dict(nap="obe" if c[1] == "обе" else "dlinnye", z=chislo(c[2]), k=chislo(c[3]),
                       cel=chislo(cel[1]) if cel else None, vr=vr[1] if vr else None,
                       okno=int(okno[1]) if okno else 20, rynok=pr.startswith("рынок:"), sem=re.search(r"`(\w+)`", c[6])[1])
    return r


def ozhidanie(row, sila):
    """Набор правил S1 (`z`) или S2 (`polosa`) по строке карточки и разделу «Общие»: 10m/10m, основная сессия, выход net, тренд — нет."""
    ro = {"sila": sila, "okno": row["okno"], "porog": row["z"] if sila == "z" else row["k"], "cel": row["cel"], "vyhod_vremya": row["vr"]}
    s = {"tf_signala": "10m", "tf_vhoda": "10m", "sessii": "osnovnaya", "napravleniya": row["nap"], "razryv_otkr": ro,
         "trend": {"rezhim": "net"}, "vyhod": {"srednyaya": {"tip": "net"}, "atr_okno": 14, "pauza": 0}, "parametry": {"rezhim": "postoyannye"}}
    if row["rynok"]:
        s["rynok"] = dict(RYNOK200)
    return s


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


def test_tablica_12_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = tekst()
    assert "Попытки № 677–700 (12 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 677" in t
    assert "`okno` 20; S1 — `sila = z`, S2 — `sila = polosa`; `cel` — нет; выход по закрытию дня; тренд — нет; рынок — нет" in t
    g = lambda k: [rows[h][k] for h in IDS]
    assert g("sem") == (["razr_otkr_obe"] * 4 + ["razr_otkr_dl"] * 2 + ["razr_otkr_obe"] + ["razr_otkr_obe_cel"] * 2
                        + ["razr_otkr_dl_cel", "razr_otkr_dl_rynok", "razr_otkr_obe"])
    assert g("nap") == ["obe"] * 4 + ["dlinnye"] * 2 + ["obe"] * 3 + ["dlinnye"] * 2 + ["obe"]
    assert g("z") == [1.0, 1.5, 2.0, 3.0, 1.5, 2.0, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5]
    assert g("k") == [1.5, 2.0, 2.5, 3.0, 2.0, 2.5, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
    assert g("cel") == [None] * 7 + [1.0, 0.5, 0.5, None, None]
    assert g("vr") == [None] * 6 + ["11:50"] + [None] * 5
    assert g("okno") == [20] * 11 + [60]
    assert g("rynok") == [False] * 10 + [True, False]


@pytest.mark.parametrize("hid", IDS)
def test_t_ravny_tablice_karty(hid):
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
        assert (ra.porog, rb.porog) == (r["z"], r["k"]), h
        assert ra.okno == rb.okno == r["okno"] and ra.cel == rb.cel == r["cel"] and ra.vyhod_vremya == rb.vyhod_vremya == r["vr"], h
        assert a.vyhod.srednyaya.tip == b.vyhod.srednyaya.tip == "net" and a.vyhod.max_bar is None and b.vyhod.max_bar is None, h
        assert a.trend.rezhim == b.trend.rezhim == "net", h
    assert z("T07").S1.razryv_otkr.vyhod_vremya == z("T07").S2.razryv_otkr.vyhod_vremya == "11:50"
    assert [z(h).S1.razryv_otkr.cel for h in ("T08", "T09", "T10")] == [1.0, 0.5, 0.5]
    assert z("T11").S1.rynok == z("T11").S2.rynok == variant.zagruzit(VAR / "I06.json").S1.rynok
    assert all(z(h).S1.rynok.rezhim == "net" for h in IDS if h != "T11")
    assert all("rynok" not in zag(h)[s] for h in IDS if h != "T11" for s in ("S1", "S2"))
    assert all("vhod" not in zag(h)[s] and "max_bar" not in zag(h)[s]["vyhod"] for h in IDS for s in ("S1", "S2"))


def test_heshi_12_razlichny_i_otlichny_ot_prezhnih():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 12, sorted(h.items())
    prezhnie = [p for p in VAR.glob("*.json") if not p.stem.startswith(SVOI) and "sborka" not in json.loads(p.read_text(encoding="utf-8"))]
    chuzhie = {variant.hesh(variant.zagruzit(p)) for p in prezhnie}
    assert len(prezhnie) >= 322 and len(chuzhie) >= 322
    assert not (set(h.values()) & chuzhie)


def blok(v):
    """Правила без id, описания, семейства, оговорки: (den, dividendy, S1, S2) — нормализованно, с умолчаниями загрузчика."""
    return (v.den, v.dividendy, dataclasses.asdict(v.S1), dataclasses.asdict(v.S2))


def test_net_povtorov_prezhnih_pravil():
    prezhnie = {p.stem: blok(variant.zagruzit(p)) for p in VAR.glob("*.json") if not p.stem.startswith(SVOI) and "sborka" not in json.loads(p.read_text(encoding="utf-8"))}
    assert len(prezhnie) >= 322
    for hid in IDS:
        b = blok(variant.zagruzit(VAR / f"{hid}.json"))
        sovpali = sorted(k for k, p in prezhnie.items() if p == b)
        assert sovpali == [], (hid, sovpali)
    novye = [blok(variant.zagruzit(VAR / f"{hid}.json")) for hid in IDS]
    assert all(novye[i] != novye[j] for i in range(12) for j in range(i))
    assert all(n[2] != n[3] for n in novye)
    q14 = blok(variant.zagruzit(VAR / "Q14.json"))                                    # самопроверка ловушки
    assert [k for k, p in prezhnie.items() if p == q14] == ["Q14"]


def test_spisok_i_klyuchi_kartochki_kruga_17():
    k = json.loads((VAR / "KARTOCHKA_17.json").read_text(encoding="utf-8"))
    assert k == {"karta": 17, "varianty": IDS, "popytka_nachalo": 677, "opredelenie": "s_dividendami", "shkala": "kalendarnaya"}
    assert len(k["varianty"]) == 12 and sorted(p.stem for p in VAR.glob("T[0-9][0-9].json")) == IDS


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_17_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(196, 196 + len(nomera))) and len(nomera) >= 10
    for tema in ("I06.json", "razryv_otkr.sila = z", "polosa", "`cel`", "`okno`", "`vyhod_vremya`", "11:50", "obe", "dlinnye", "10m",
                 "srednyaya.tip = net", "tf_signala = tf_vhoda = 10m", "Семейства", "Р1–Р195", "677", "K28", "sessii = osnovnaya", "den = osnovnaya"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    ro = lambda s: (lambda m: m[s]["razryv_otkr"])
    cases = [
        ("T01", lambda m: m["S1"]["razryv_otkr"].__setitem__("porog", 1.5), ["S1"]),
        ("T01", lambda m: m["S2"]["razryv_otkr"].__setitem__("porog", 2.0), ["S2"]),
        ("T04", lambda m: m["S2"]["razryv_otkr"].__setitem__("porog", 2.5), ["S2"]),
        ("T01", lambda m: m["S1"]["razryv_otkr"].__setitem__("sila", "polosa"), ["S1"]),
        ("T01", lambda m: m["S2"]["razryv_otkr"].__setitem__("sila", "z"), ["S2"]),
        ("T01", lambda m: m["S1"].__setitem__("razryv_otkr", None), ["S1"]),
        ("T12", lambda m: m["S1"]["razryv_otkr"].__setitem__("okno", 20), ["S1"]),
        ("T12", lambda m: m["S2"]["razryv_otkr"].__setitem__("okno", 20), ["S2"]),
        ("T01", lambda m: m["S2"]["razryv_otkr"].__setitem__("okno", 60), ["S2"]),
        ("T07", lambda m: m["S1"]["razryv_otkr"].__setitem__("vyhod_vremya", None), ["S1"]),
        ("T07", lambda m: m["S2"]["razryv_otkr"].__setitem__("vyhod_vremya", "12:00"), ["S2"]),
        ("T01", lambda m: m["S1"]["razryv_otkr"].__setitem__("vyhod_vremya", "11:50"), ["S1"]),
        ("T08", lambda m: m["S1"]["razryv_otkr"].__setitem__("cel", 0.5), ["S1"]),
        ("T09", lambda m: m["S2"]["razryv_otkr"].__setitem__("cel", 1.0), ["S2"]),
        ("T10", lambda m: m["S2"]["razryv_otkr"].__setitem__("cel", None), ["S2"]),
        ("T02", lambda m: m["S1"]["razryv_otkr"].__setitem__("cel", 0.5), ["S1"]),
        ("T01", lambda m: m["S1"].__setitem__("napravleniya", "dlinnye"), ["S1"]),
        ("T05", lambda m: m["S2"].__setitem__("napravleniya", "obe"), ["S2"]),
        ("T11", lambda m: m["S1"]["rynok"].__setitem__("okno", 100), ["S1"]),
        ("T11", lambda m: m["S2"].__delitem__("rynok"), ["S2"]),
        ("T11", lambda m: m["S1"]["rynok"].__setitem__("rezhim", "nizhe"), ["S1"]),
        ("T02", lambda m: m["S2"].__setitem__("rynok", dict(RYNOK200)), ["S2"]),
        ("T02", lambda m: m["S1"].__setitem__("trend", {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False}), ["S1"]),
        ("T01", lambda m: m["S1"].__setitem__("tf_signala", "1d"), ["S1"]),
        ("T01", lambda m: m["S2"].__setitem__("tf_vhoda", "1d"), ["S2"]),
        ("T01", lambda m: m["S1"].__setitem__("sessii", "vse"), ["S1"]),
        ("T01", lambda m: m["S2"]["vyhod"].__setitem__("max_bar", 5), ["S2"]),
        ("T01", lambda m: m["S1"]["vyhod"].__setitem__("srednyaya", {"tip": "peresechenie"}), ["S1"]),
        ("T01", lambda m: m["S2"].__setitem__("vhod", {"okno": 20, "porog": 2.0}), ["S2"]),
        ("T01", lambda m: m.__setitem__("den", "fajl"), ["den"]),
        ("T01", lambda m: m.__setitem__("dividendy", False), ["dividendy"]),
        ("T01", lambda m: m.__setitem__("semejstvo", "razr_otkr_dl"), ["semejstvo"]),
        ("T01", lambda m: m.__setitem__("id", "T02"), ["id"]),
        ("T01", lambda m: m.__setitem__("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    assert sverit("T01", zag("T02"), rows) != []                                       # карточка другого варианта
    assert ro("S1")(zag("T01"))["porog"] == 1.0
