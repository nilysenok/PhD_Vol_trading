"""K15-21a, круг 21: 12 карточек `varianty/Y01.json … Y12.json` равны таблице и разделу «Общие» `KARTOCHKA_21.md`; все 12 вариантов читаются
загрузчиком движка (K28 + K30: `sila = polosa_razryva` у S2); список и три ключа карточки круга; толкования Р241… записаны; вариант целиком
(пара S1+S2, без id, описания, семейства, оговорки) не повторяет ни один прежний вариант. Совпадение одного S1 с прежним вариантом
повтором не считается — проверяется отдельно.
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
KARTA = DOC / "KARTOCHKA_21.md"
VAR = DOC / "varianty"
IDS = [f"Y{i:02d}" for i in range(1, 13)]
OGOV = "вариант разрыва на открытии: см. оговорку KARTOCHKA_21"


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
        if not re.match(r"^\| Y\d\d \|", ln):
            continue
        c = kletki(ln)
        assert len(c) == 7 and c[0] not in r, ln
        vr = re.search(r"`vyhod_vremya` `(\d\d:\d\d)`", c[5])
        if vr is None and c[5].startswith("12:00"):
            vr = ["", "11:50"]                                                         # «12:00» = бар 11:50 (Р244)
        r[c[0]] = dict(z=chislo(c[1]), okno2=int(c[2]), k=chislo(c[3]), cel=None if c[4] == "нет" else chislo(c[4]),
                       vr=vr[1] if vr else None, sem=re.search(r"`(\w+)`", c[6])[1])
    return r


def ozhidanie(row, sila):
    """Набор правил S1 (`z`, окно 20) или S2 (`polosa_razryva`, окно из таблицы): 10m/10m, основная сессия, обе стороны, выход net, тренд — нет."""
    s1 = sila == "z"
    ro = {"sila": sila, "okno": 20 if s1 else row["okno2"], "porog": row["z"] if s1 else row["k"], "cel": row["cel"],
          "vyhod_vremya": row["vr"]}
    return {"tf_signala": "10m", "tf_vhoda": "10m", "sessii": "osnovnaya", "napravleniya": "obe", "razryv_otkr": ro,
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
    """Варианты кругов после 21-го — по спискам KARTOCHKA_N.json с N > 21 (новый круг тест не роняет)."""
    return {h for f in VAR.glob("KARTOCHKA_*.json") if int(f.stem.split("_")[1]) > 21
            for h in json.loads(f.read_text(encoding="utf-8"))["varianty"]}


def prezhnie_json():
    pozdnie = pozdnie_varianty()
    return [p for p in VAR.glob("*.json") if not p.stem.startswith("KARTOCHKA") and p.stem not in IDS and p.stem not in pozdnie
            and "sborka" not in json.loads(p.read_text(encoding="utf-8"))]


def test_tablica_12_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = tekst()
    assert "Попытки № 753–776 (12 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 753" in t and '"bez_luchshih_dnej": 3' in t
    assert "стороны — обе; S1 — `sila = z`, `okno` 20; S2 — `sila = polosa_razryva`" in t
    g = lambda k: [rows[h][k] for h in IDS]
    assert g("sem") == ["razr_otkr_polosa_razr_cel"] * 10 + ["razr_otkr_polosa_razr", "razr_otkr_polosa_razr_cel"]
    assert g("z") == [2.0] * 6 + [2.5, 2.5] + [2.0] * 4
    assert g("okno2") == [60, 60, 60, 120, 250, 20, 60, 60, 60, 60, 60, 60]
    assert g("k") == [3.0, 4.0, 5.0, 4.0, 4.0, 4.0, 4.0, 5.0, 4.0, 4.0, 4.0, 6.0]
    assert g("cel") == [0.5] * 8 + [0.75, 0.5, None, 0.5]
    assert g("vr") == [None] * 9 + ["11:50"] + [None] * 2


@pytest.mark.parametrize("hid", IDS)
def test_y_ravny_tablice_karty(hid):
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
        assert a.napravleniya == b.napravleniya == "obe", h
        assert (ra.porog, rb.porog) == (r["z"], r["k"]) and (ra.okno, rb.okno) == (20, r["okno2"]), h
        assert ra.cel == rb.cel == r["cel"] and ra.vyhod_vremya == rb.vyhod_vremya == r["vr"], h
        assert a.vyhod.srednyaya.tip == b.vyhod.srednyaya.tip == "net" and a.vyhod.max_bar is None and b.vyhod.max_bar is None, h
        assert a.trend.rezhim == b.trend.rezhim == "net" and a.rynok.rezhim == b.rynok.rezhim == "net", h
    assert z("Y10").S1.razryv_otkr.vyhod_vremya == z("Y10").S2.razryv_otkr.vyhod_vremya == "11:50"
    assert z("Y10").S1.razryv_otkr.cel == z("Y10").S2.razryv_otkr.cel == 0.5
    assert z("Y11").S1.razryv_otkr.cel is None and z("Y11").S2.razryv_otkr.cel is None
    assert z("Y09").S1.razryv_otkr.cel == z("Y09").S2.razryv_otkr.cel == 0.75
    assert all("rynok" not in zag(h)[s] and "vhod" not in zag(h)[s] and "max_bar" not in zag(h)[s]["vyhod"]
               for h in IDS for s in ("S1", "S2"))


def test_heshi_12_razlichny_i_otlichny_ot_prezhnih():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 12, sorted(h.items())
    prezhnie = prezhnie_json()
    chuzhie = {variant.hesh(variant.zagruzit(p)) for p in prezhnie}
    assert len(prezhnie) >= 356 and len(chuzhie) >= 356
    assert not (set(h.values()) & chuzhie)


def blok(v):
    """Правила без id, описания, семейства, оговорки: (den, dividendy, S1, S2) — нормализованно, с умолчаниями загрузчика."""
    return (v.den, v.dividendy, dataclasses.asdict(v.S1), dataclasses.asdict(v.S2))


def test_net_povtorov_prezhnih_pravil_celikom():
    prezhnie = {p.stem: blok(variant.zagruzit(p)) for p in prezhnie_json()}
    assert len(prezhnie) >= 356
    for hid in IDS:
        b = blok(variant.zagruzit(VAR / f"{hid}.json"))
        sovpali = sorted(k for k, p in prezhnie.items() if p == b)
        assert sovpali == [], (hid, sovpali)
    novye = [blok(variant.zagruzit(VAR / f"{hid}.json")) for hid in IDS]
    assert all(novye[i] != novye[j] for i in range(12) for j in range(i))
    assert all(n[2] != n[3] for n in novye)
    q14 = blok(variant.zagruzit(VAR / "Q14.json"))                                    # самопроверка ловушки
    assert [k for k, p in prezhnie.items() if p == q14] == ["Q14"]


SOVPADENIYA_S1 = {**{h: ["X11"] for h in ("Y01", "Y02", "Y03", "Y04", "Y05", "Y06", "Y12")},
                  "Y11": ["T03", "U01", "U02", "U03", "U05", "X01", "X02", "X03", "X10"]}


def test_s1_sovpadenie_s_prezhnimi():
    """Совпадения одного S1 с прежними вариантами повтором не считаются (Y01–Y06, Y12 — X11, названо в карточке; Y11 — T03 и др., в
    карточке не названо, записано в Р245); перечень — в отчёте."""
    prezhnie = {p.stem: blok(variant.zagruzit(p))[2] for p in prezhnie_json()}
    sov = {h: sorted(k for k, p in prezhnie.items() if p == blok(variant.zagruzit(VAR / f"{h}.json"))[2]) for h in IDS}
    assert {h: s for h, s in sov.items() if s} == SOVPADENIYA_S1
    assert "повторяет S1 варианта X11" in tekst()
    s2 = {p.stem: blok(variant.zagruzit(p))[3] for p in prezhnie_json()}
    assert not any(blok(variant.zagruzit(VAR / f"{h}.json"))[3] in s2.values() for h in IDS)      # S2 нигде раньше не встречался


def test_spisok_i_klyuchi_kartochki_kruga_21():
    k = json.loads((VAR / "KARTOCHKA_21.json").read_text(encoding="utf-8"))
    assert k == {"karta": 21, "varianty": IDS, "popytka_nachalo": 753, "opredelenie": "s_dividendami", "shkala": "kalendarnaya",
                 "bez_luchshih_dnej": 3}
    assert len(k["varianty"]) == 12 and sorted(p.stem for p in VAR.glob("Y[0-9][0-9].json")) == IDS


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_21_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(241, 241 + len(nomera))) and len(nomera) >= 10
    for tema in ("razryv_otkr.sila = z", "polosa_razryva", "`cel`", "`okno`", "`vyhod_vremya`", "11:50", "obe", "10m",
                 "srednyaya.tip = net", "tf_signala = tf_vhoda = 10m", "Семейства", "Р1–Р240", "753", "K28", "K30",
                 "sessii = osnovnaya", "den = osnovnaya", "bez_luchshih_dnej", "X11", "T03", "0,5", "0,75", "null"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    cases = [
        ("Y01", lambda m: m["S1"]["razryv_otkr"].__setitem__("porog", 2.5), ["S1"]),
        ("Y01", lambda m: m["S2"]["razryv_otkr"].__setitem__("porog", 4.0), ["S2"]),
        ("Y03", lambda m: m["S2"]["razryv_otkr"].__setitem__("porog", 4.0), ["S2"]),
        ("Y07", lambda m: m["S1"]["razryv_otkr"].__setitem__("porog", 2.0), ["S1"]),
        ("Y12", lambda m: m["S2"]["razryv_otkr"].__setitem__("porog", 5.0), ["S2"]),
        ("Y02", lambda m: m["S2"]["razryv_otkr"].__setitem__("sila", "polosa"), ["S2"]),
        ("Y02", lambda m: m["S1"]["razryv_otkr"].__setitem__("sila", "polosa_razryva"), ["S1"]),
        ("Y02", lambda m: m["S2"]["razryv_otkr"].__setitem__("sila", "z"), ["S2"]),
        ("Y02", lambda m: m["S1"].__setitem__("razryv_otkr", None), ["S1"]),
        ("Y02", lambda m: m["S1"]["razryv_otkr"].__setitem__("okno", 60), ["S1"]),
        ("Y02", lambda m: m["S2"]["razryv_otkr"].__setitem__("okno", 20), ["S2"]),
        ("Y04", lambda m: m["S2"]["razryv_otkr"].__setitem__("okno", 60), ["S2"]),
        ("Y05", lambda m: m["S2"]["razryv_otkr"].__setitem__("okno", 120), ["S2"]),
        ("Y06", lambda m: m["S2"]["razryv_otkr"].__setitem__("okno", 60), ["S2"]),
        ("Y10", lambda m: m["S1"]["razryv_otkr"].__setitem__("vyhod_vremya", None), ["S1"]),
        ("Y10", lambda m: m["S2"]["razryv_otkr"].__setitem__("vyhod_vremya", "12:00"), ["S2"]),
        ("Y10", lambda m: m["S2"]["razryv_otkr"].__setitem__("vyhod_vremya", "10:40"), ["S2"]),
        ("Y02", lambda m: m["S1"]["razryv_otkr"].__setitem__("vyhod_vremya", "11:50"), ["S1"]),
        ("Y09", lambda m: m["S1"]["razryv_otkr"].__setitem__("cel", 0.5), ["S1"]),
        ("Y09", lambda m: m["S2"]["razryv_otkr"].__setitem__("cel", None), ["S2"]),
        ("Y02", lambda m: m["S2"]["razryv_otkr"].__setitem__("cel", 0.75), ["S2"]),
        ("Y11", lambda m: m["S1"]["razryv_otkr"].__setitem__("cel", 0.5), ["S1"]),
        ("Y02", lambda m: m["S1"].__setitem__("napravleniya", "dlinnye"), ["S1"]),
        ("Y02", lambda m: m["S2"].__setitem__("napravleniya", "korotkie"), ["S2"]),
        ("Y02", lambda m: m["S2"].__setitem__("rynok", {"rezhim": "vyshe", "tf": "1d", "okno": 200}), ["S2"]),
        ("Y02", lambda m: m["S1"].__setitem__("trend", {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False}), ["S1"]),
        ("Y02", lambda m: m["S1"].__setitem__("tf_signala", "1d"), ["S1"]),
        ("Y02", lambda m: m["S2"].__setitem__("tf_vhoda", "1d"), ["S2"]),
        ("Y02", lambda m: m["S1"].__setitem__("sessii", "vse"), ["S1"]),
        ("Y02", lambda m: m["S2"]["vyhod"].__setitem__("max_bar", 5), ["S2"]),
        ("Y02", lambda m: m["S1"]["vyhod"].__setitem__("srednyaya", {"tip": "peresechenie"}), ["S1"]),
        ("Y02", lambda m: m["S2"].__setitem__("vhod", {"okno": 20, "porog": 2.0}), ["S2"]),
        ("Y02", lambda m: m.__setitem__("den", "fajl"), ["den"]),
        ("Y02", lambda m: m.__setitem__("dividendy", False), ["dividendy"]),
        ("Y02", lambda m: m.__setitem__("semejstvo", "razr_otkr_polosa_razr"), ["semejstvo"]),
        ("Y11", lambda m: m.__setitem__("semejstvo", "razr_otkr_polosa_razr_cel"), ["semejstvo"]),
        ("Y02", lambda m: m.__setitem__("id", "Y03"), ["id"]),
        ("Y02", lambda m: m.__setitem__("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    assert sverit("Y01", zag("Y02"), rows) != []                                       # карточка другого варианта
    assert zag("Y01")["S1"]["razryv_otkr"]["okno"] == 20 and zag("Y01")["S2"]["razryv_otkr"]["okno"] == 60
    assert zag("Y05")["S2"]["razryv_otkr"]["okno"] == 250
