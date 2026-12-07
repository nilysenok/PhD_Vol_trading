"""K15-20a, круг 20: 12 карточек `varianty/X01.json … X12.json` равны таблице и разделу «Общие» `KARTOCHKA_20.md`; все 12 вариантов читаются
загрузчиком движка (K28 + K30: `sila = polosa_razryva` у S2); список и три ключа карточки круга; толкования Р229… записаны; вариант целиком
(пара S1+S2, без id, описания, семейства, оговорки) не повторяет ни один прежний вариант. Совпадение одного S1 с прежним вариантом повтором
не считается — проверяется отдельно.
Ожидание строится из текста карточки (разбор таблицы), не из JSON. Счёта нет: только `variant.zagruzit`, `variant.hesh`.
Мутанты: подмена sila, порога, окна, cel, vyhod_vremya, направлений, рынка, тренда, ТФ, сессии, max_bar, выхода-средней, семейства, den,
dividendy, лишний ключ — ловятся."""
import copy
import dataclasses
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_20.md"
VAR = DOC / "varianty"
IDS = [f"X{i:02d}" for i in range(1, 13)]
OGOV = "вариант разрыва на открытии: см. оговорку KARTOCHKA_20"
SVOI = ("X", "KARTOCHKA")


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
        if not re.match(r"^\| X\d\d \|", ln):
            continue
        c = kletki(ln)
        assert len(c) == 7 and c[0] not in r, ln
        vyh = c[5]
        cel = re.search(r"`cel` (\d+(?:,\d+)?)", vyh)
        vr = re.search(r"`vyhod_vremya` `(\d\d:\d\d)`", vyh)
        if vr is None and vyh.startswith("12:00"):
            vr = ["", "11:50"]                                                         # «12:00» = бар 11:50 (Р234)
        assert c[1] in ("обе", "длинные"), ln
        r[c[0]] = dict(nap="obe" if c[1] == "обе" else "dlinnye", z=chislo(c[2]), okno2=int(c[3]), k=chislo(c[4]),
                       cel=chislo(cel[1]) if cel else None, vr=vr[1] if vr else None, sem=re.search(r"`(\w+)`", c[6])[1])
    return r


def ozhidanie(row, sila):
    """Набор правил S1 (`z`, окно 20) или S2 (`polosa_razryva`, окно из таблицы): 10m/10m, основная сессия, выход net, тренд — нет."""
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
    if j.get("S2") != ozhidanie(row, "polosa_razryva"):
        bad.append("S2")
    if set(j) - {"id", "opisanie", "semejstvo", "ogovorka", "dividendy", "den", "S1", "S2"}:
        bad.append("lishnee")
    return bad


def pozdnie_varianty():
    """Варианты кругов после 20-го — по спискам KARTOCHKA_N.json с N > 20 (новый круг тест не роняет)."""
    return {h for f in VAR.glob("KARTOCHKA_*.json") if int(f.stem.split("_")[1]) > 20
            for h in json.loads(f.read_text(encoding="utf-8"))["varianty"]}


def prezhnie_json():
    pozdnie = pozdnie_varianty()
    return [p for p in VAR.glob("*.json") if not p.stem.startswith(SVOI) and p.stem not in pozdnie
            and "sborka" not in json.loads(p.read_text(encoding="utf-8"))]


def test_tablica_12_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = tekst()
    assert "Попытки № 729–752 (12 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 729" in t and '"bez_luchshih_dnej": 3' in t
    assert ("S1 — `sila = z`, `okno` 20; S2 — `sila = polosa_razryva`; `cel` — нет; выход по закрытию дня; тренд — нет; рынок — нет") in t
    g = lambda k: [rows[h][k] for h in IDS]
    assert g("sem") == ["razr_otkr_polosa_razr"] * 8 + ["razr_otkr_polosa_razr_dl", "razr_otkr_polosa_razr",
                                                          "razr_otkr_polosa_razr_cel", "razr_otkr_polosa_razr"]
    assert g("nap") == ["obe"] * 8 + ["dlinnye", "obe", "obe", "obe"]
    assert g("z") == [2.0, 2.0, 2.0, 2.5, 2.5, 3.0, 2.0, 2.5, 2.0, 2.0, 2.0, 1.5]
    assert g("okno2") == [20, 60, 60, 60, 120, 120, 60, 60, 60, 250, 60, 60]
    assert g("k") == [2.0, 2.0, 2.5, 2.5, 2.5, 3.0, 2.0, 2.5, 2.0, 2.5, 2.0, 1.5]
    assert g("cel") == [None] * 10 + [0.5, None]
    assert g("vr") == [None] * 6 + ["11:50", "11:50"] + [None] * 4


@pytest.mark.parametrize("hid", IDS)
def test_x_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True
    assert v.S1.tf_signala == v.S2.tf_signala == v.S1.tf_vhoda == v.S2.tf_vhoda == "10m"
    assert v.S1.sessii == v.S2.sessii == "osnovnaya" and v.S1.ansambl is None
    assert v.S1.razryv_otkr is not None and v.S2.razryv_otkr is not None
    assert v.S1.razryv_otkr.sila == "z" and v.S2.razryv_otkr.sila == "polosa_razryva"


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
    assert z("X07").S1.razryv_otkr.vyhod_vremya == z("X07").S2.razryv_otkr.vyhod_vremya == "11:50"
    assert z("X08").S2.razryv_otkr.vyhod_vremya == "11:50"
    assert z("X11").S1.razryv_otkr.cel == z("X11").S2.razryv_otkr.cel == 0.5
    assert z("X09").S1.napravleniya == z("X09").S2.napravleniya == "dlinnye"
    assert all("rynok" not in zag(h)[s] and "vhod" not in zag(h)[s] and "max_bar" not in zag(h)[s]["vyhod"]
               for h in IDS for s in ("S1", "S2"))


def test_heshi_12_razlichny_i_otlichny_ot_prezhnih():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 12, sorted(h.items())
    prezhnie = prezhnie_json()
    chuzhie = {variant.hesh(variant.zagruzit(p)) for p in prezhnie}
    assert len(prezhnie) >= 344 and len(chuzhie) >= 344
    assert not (set(h.values()) & chuzhie)


def blok(v):
    """Правила без id, описания, семейства, оговорки: (den, dividendy, S1, S2) — нормализованно, с умолчаниями загрузчика."""
    return (v.den, v.dividendy, dataclasses.asdict(v.S1), dataclasses.asdict(v.S2))


def test_net_povtorov_prezhnih_pravil_celikom():
    prezhnie = {p.stem: blok(variant.zagruzit(p)) for p in prezhnie_json()}
    assert len(prezhnie) >= 344
    for hid in IDS:
        b = blok(variant.zagruzit(VAR / f"{hid}.json"))
        sovpali = sorted(k for k, p in prezhnie.items() if p == b)
        assert sovpali == [], (hid, sovpali)
    novye = [blok(variant.zagruzit(VAR / f"{hid}.json")) for hid in IDS]
    assert all(novye[i] != novye[j] for i in range(12) for j in range(i))
    assert all(n[2] != n[3] for n in novye)
    q14 = blok(variant.zagruzit(VAR / "Q14.json"))                                    # самопроверка ловушки
    assert [k for k, p in prezhnie.items() if p == q14] == ["Q14"]


def test_s1_sovpadenie_s_prezhnimi():
    """Совпадения одного S1 с прежними вариантами повтором не считаются (названо в карточке, «Оговорки до счёта», и в Р237); перечень — в отчёте."""
    prezhnie = {p.stem: blok(variant.zagruzit(p))[2] for p in prezhnie_json()}
    sov = {h: sorted(k for k, p in prezhnie.items() if p == blok(variant.zagruzit(VAR / f"{h}.json"))[2]) for h in IDS}
    assert {h: s for h, s in sov.items() if s} == SOVPADENIYA_S1
    assert "Запись S1 повторяет варианты кругов 17–18" in tekst()


SOVPADENIYA_S1 = {"X01": ["T03", "U01", "U02", "U03", "U05"], "X02": ["T03", "U01", "U02", "U03", "U05"],
                  "X03": ["T03", "U01", "U02", "U03", "U05"], "X04": ["U04"], "X05": ["U04"], "X06": ["T04"], "X07": ["U06"],
                  "X08": ["U07"], "X09": ["T06", "U08"], "X10": ["T03", "U01", "U02", "U03", "U05"], "X12": ["T02"]}


def test_spisok_i_klyuchi_kartochki_kruga_20():
    k = json.loads((VAR / "KARTOCHKA_20.json").read_text(encoding="utf-8"))
    assert k == {"karta": 20, "varianty": IDS, "popytka_nachalo": 729, "opredelenie": "s_dividendami", "shkala": "kalendarnaya",
                 "bez_luchshih_dnej": 3}
    assert len(k["varianty"]) == 12 and sorted(p.stem for p in VAR.glob("X[0-9][0-9].json")) == IDS


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_20_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(229, 229 + len(nomera))) and len(nomera) >= 10
    for tema in ("razryv_otkr.sila = z", "polosa_razryva", "`cel`", "`okno`", "`vyhod_vremya`", "11:50", "obe", "dlinnye", "10m",
                 "srednyaya.tip = net", "tf_signala = tf_vhoda = 10m", "Семейства", "Р1–Р228", "729", "K28", "K30",
                 "sessii = osnovnaya", "den = osnovnaya", "bez_luchshih_dnej", "T03", "0,5"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    cases = [
        ("X01", lambda m: m["S1"]["razryv_otkr"].__setitem__("porog", 2.5), ["S1"]),
        ("X01", lambda m: m["S2"]["razryv_otkr"].__setitem__("porog", 2.5), ["S2"]),
        ("X03", lambda m: m["S2"]["razryv_otkr"].__setitem__("porog", 2.0), ["S2"]),
        ("X04", lambda m: m["S1"]["razryv_otkr"].__setitem__("porog", 2.0), ["S1"]),
        ("X12", lambda m: m["S1"]["razryv_otkr"].__setitem__("porog", 2.0), ["S1"]),
        ("X01", lambda m: m["S2"]["razryv_otkr"].__setitem__("sila", "polosa"), ["S2"]),
        ("X01", lambda m: m["S1"]["razryv_otkr"].__setitem__("sila", "polosa_razryva"), ["S1"]),
        ("X01", lambda m: m["S2"]["razryv_otkr"].__setitem__("sila", "z"), ["S2"]),
        ("X01", lambda m: m["S1"].__setitem__("razryv_otkr", None), ["S1"]),
        ("X01", lambda m: m["S1"]["razryv_otkr"].__setitem__("okno", 60), ["S1"]),
        ("X01", lambda m: m["S2"]["razryv_otkr"].__setitem__("okno", 60), ["S2"]),
        ("X02", lambda m: m["S2"]["razryv_otkr"].__setitem__("okno", 20), ["S2"]),
        ("X05", lambda m: m["S2"]["razryv_otkr"].__setitem__("okno", 60), ["S2"]),
        ("X10", lambda m: m["S2"]["razryv_otkr"].__setitem__("okno", 120), ["S2"]),
        ("X07", lambda m: m["S1"]["razryv_otkr"].__setitem__("vyhod_vremya", None), ["S1"]),
        ("X07", lambda m: m["S2"]["razryv_otkr"].__setitem__("vyhod_vremya", "12:00"), ["S2"]),
        ("X08", lambda m: m["S2"]["razryv_otkr"].__setitem__("vyhod_vremya", "10:40"), ["S2"]),
        ("X01", lambda m: m["S1"]["razryv_otkr"].__setitem__("vyhod_vremya", "11:50"), ["S1"]),
        ("X11", lambda m: m["S1"]["razryv_otkr"].__setitem__("cel", 1.0), ["S1"]),
        ("X11", lambda m: m["S2"]["razryv_otkr"].__setitem__("cel", None), ["S2"]),
        ("X02", lambda m: m["S1"]["razryv_otkr"].__setitem__("cel", 0.5), ["S1"]),
        ("X01", lambda m: m["S1"].__setitem__("napravleniya", "dlinnye"), ["S1"]),
        ("X09", lambda m: m["S2"].__setitem__("napravleniya", "obe"), ["S2"]),
        ("X01", lambda m: m["S2"].__setitem__("rynok", {"rezhim": "vyshe", "tf": "1d", "okno": 200}), ["S2"]),
        ("X02", lambda m: m["S1"].__setitem__("trend", {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False}), ["S1"]),
        ("X01", lambda m: m["S1"].__setitem__("tf_signala", "1d"), ["S1"]),
        ("X01", lambda m: m["S2"].__setitem__("tf_vhoda", "1d"), ["S2"]),
        ("X01", lambda m: m["S1"].__setitem__("sessii", "vse"), ["S1"]),
        ("X01", lambda m: m["S2"]["vyhod"].__setitem__("max_bar", 5), ["S2"]),
        ("X01", lambda m: m["S1"]["vyhod"].__setitem__("srednyaya", {"tip": "peresechenie"}), ["S1"]),
        ("X01", lambda m: m["S2"].__setitem__("vhod", {"okno": 20, "porog": 2.0}), ["S2"]),
        ("X01", lambda m: m.__setitem__("den", "fajl"), ["den"]),
        ("X01", lambda m: m.__setitem__("dividendy", False), ["dividendy"]),
        ("X01", lambda m: m.__setitem__("semejstvo", "razr_otkr_polosa_razr_dl"), ["semejstvo"]),
        ("X09", lambda m: m.__setitem__("semejstvo", "razr_otkr_polosa_razr"), ["semejstvo"]),
        ("X11", lambda m: m.__setitem__("semejstvo", "razr_otkr_polosa_razr"), ["semejstvo"]),
        ("X01", lambda m: m.__setitem__("id", "X02"), ["id"]),
        ("X01", lambda m: m.__setitem__("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    assert sverit("X01", zag("X02"), rows) != []                                       # карточка другого варианта
    assert zag("X01")["S1"]["razryv_otkr"]["okno"] == 20 and zag("X01")["S2"]["razryv_otkr"]["okno"] == 20
    assert zag("X10")["S2"]["razryv_otkr"]["okno"] == 250
