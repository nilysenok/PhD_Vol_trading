"""K15-16a, круг 16: 12 карточек `varianty/R01.json … R12.json` равны таблице и разделу «Общие» `KARTOCHKA_16.md`; все 12 вариантов читаются
загрузчиком движка (K28: блок `nochnoj`); список и два ключа карточки круга; толкования Р181… записаны; блоки S1 и S2 (без id, описания,
семейства, оговорки) не повторяют ни один прежний вариант (варианты соседнего круга 17 — `T*` — не считаются). Ожидание строится из текста
карточки (разбор таблицы), не из JSON. Счёта нет: только `variant.zagruzit`, `variant.hesh`. Мутанты: подмена порога, окна, выхода,
времени выхода, рынка, тренда, ТФ, направлений, семейства, den, dividendy, лишний ключ, max_bar — ловятся."""
import copy
import dataclasses
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_16.md"
VAR = DOC / "varianty"
IDS = [f"R{i:02d}" for i in range(1, 13)]
OGOV = "вариант ночного возврата: см. оговорку KARTOCHKA_16"
SVOI = ("R", "T", "KARTOCHKA")                 # свои и соседнего круга 17 (параллельно) — не «прежние»
TREND200 = {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False}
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
        if not re.match(r"^\| R\d\d \|", ln):
            continue
        c = kletki(ln)
        assert len(c) == 6 and c[0] not in r, ln
        o, v = c[4], c[3]
        if v == "открытие":
            vyh = ("otkrytie", None)
        elif v.startswith("первые 10 минут"):
            vyh = ("bar", re.search(r"`(\d\d:\d\d)`", v)[1])
        else:
            assert v.startswith("первый час"), ln
            vyh = ("bar", "10:40")
        okno = re.search(r"`okno` (\d+)", o)
        r[c[0]] = dict(p1=chislo(c[1]), p2=chislo(c[2]), vyhod=vyh[0], vremya=vyh[1], okno=int(okno[1]) if okno else 20,
                       rynok=o.startswith("рынок"), trend=o.startswith("тренд"), sem=re.search(r"`(\w+)`", c[5])[1])
    return r


def ozhidanie(row, sila):
    """Набор правил S1 (`z`) или S2 (`polosa`) по строке карточки и разделу «Общие»: 10m/10m, основная сессия, длинные, тренд и рынок — нет
    (кроме указанных), выход net без max_bar."""
    s = {"tf_signala": "10m", "tf_vhoda": "10m", "sessii": "osnovnaya", "napravleniya": "dlinnye",
         "nochnoj": {"sila": sila, "okno": row["okno"], "porog": row["p1"] if sila == "z" else row["p2"], "vyhod": row["vyhod"],
                     "vyhod_vremya": row["vremya"]},
         "trend": dict(TREND200) if row["trend"] else {"rezhim": "net"},
         "vyhod": {"srednyaya": {"tip": "net"}, "atr_okno": 14, "pauza": 0}, "parametry": {"rezhim": "postoyannye"}}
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
    assert "Попытки № 653–676 (12 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 653" in t
    assert "`okno` 20; S1 — `sila = z`, S2 — `sila = polosa`; выход `otkrytie`" in t
    g = lambda k: [rows[h][k] for h in IDS]
    assert g("sem") == ["noch_otkr"] * 4 + ["noch_bar"] * 4 + ["noch_otkr_rynok", "noch_otkr_trend", "noch_otkr", "noch_bar_rynok"]
    assert g("p1") == [1.0, 1.5, 2.0, 3.0, 1.5, 1.5, 2.0, 1.0, 1.5, 1.5, 1.5, 1.5]
    assert g("p2") == [1.5, 2.0, 2.5, 3.0, 2.0, 2.0, 2.5, 1.5, 2.0, 2.0, 2.0, 2.0]
    assert g("vyhod") == ["otkrytie"] * 4 + ["bar"] * 4 + ["otkrytie"] * 3 + ["bar"]
    assert g("vremya") == [None] * 4 + ["09:50", "10:40", "10:40", "10:40"] + [None] * 3 + ["10:40"]
    assert g("okno") == [20] * 10 + [60, 20]
    assert g("rynok") == [False] * 8 + [True, False, False, True]
    assert g("trend") == [False] * 9 + [True, False, False]


@pytest.mark.parametrize("hid", IDS)
def test_r_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True
    assert v.S1.tf_signala == v.S2.tf_signala == v.S1.tf_vhoda == v.S2.tf_vhoda == "10m"
    assert v.S1.sessii == v.S2.sessii == "osnovnaya" and v.S1.napravleniya == v.S2.napravleniya == "dlinnye" and v.S1.ansambl is None
    assert v.S1.nochnoj is not None and v.S2.nochnoj is not None
    assert v.S1.nochnoj.sila == "z" and v.S2.nochnoj.sila == "polosa"
    assert v.S1.razryv_otkr is None and v.S2.razryv_otkr is None and v.S1.razryv_div is None


def test_osobye_stroki_po_tekstu_karty():
    z = lambda h: variant.zagruzit(VAR / f"{h}.json")
    rows = tablicy()
    for h in IDS:
        r, a, b = rows[h], z(h).S1, z(h).S2
        na, nb = a.nochnoj, b.nochnoj
        assert (na.porog, nb.porog) == (r["p1"], r["p2"]), h
        assert na.okno == nb.okno == r["okno"] and na.vyhod == nb.vyhod == r["vyhod"] and na.vyhod_vremya == nb.vyhod_vremya == r["vremya"], h
        assert a.vyhod.srednyaya.tip == b.vyhod.srednyaya.tip == "net" and a.vyhod.max_bar is None and b.vyhod.max_bar is None, h
    assert (z("R05").S1.nochnoj.vyhod, z("R05").S1.nochnoj.vyhod_vremya) == ("bar", "09:50")
    assert all((z(h).S1.nochnoj.vyhod, z(h).S1.nochnoj.vyhod_vremya) == ("bar", "10:40") for h in ("R06", "R07", "R08", "R12"))
    assert all((z(h).S2.nochnoj.vyhod, z(h).S2.nochnoj.vyhod_vremya) == ("otkrytie", None) for h in IDS if h not in ("R05", "R06", "R07", "R08", "R12"))
    assert z("R11").S1.nochnoj.okno == z("R11").S2.nochnoj.okno == 60
    ri = variant.zagruzit(VAR / "I06.json").S1.rynok
    assert z("R09").S1.rynok == z("R09").S2.rynok == z("R12").S1.rynok == z("R12").S2.rynok == ri
    assert all(z(h).S1.rynok.rezhim == "net" for h in IDS if h not in ("R09", "R12"))
    assert all(z(h).S1.trend.rezhim == "net" for h in IDS if h != "R10")
    assert z("R10").S1.trend.rezhim == z("R10").S2.trend.rezhim == "po_trendu" and z("R10").S2.trend.okno == 200 and z("R10").S1.trend.tf == "1d"
    assert all("rynok" not in zag(h)[s] for h in IDS if h not in ("R09", "R12") for s in ("S1", "S2"))
    assert all(k not in zag(h)[s] for h in IDS for s in ("S1", "S2") for k in ("rang", "vhod", "razryv_div", "razryv_otkr"))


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


def test_spisok_i_klyuchi_kartochki_kruga_16():
    k = json.loads((VAR / "KARTOCHKA_16.json").read_text(encoding="utf-8"))
    assert k == {"karta": 16, "varianty": IDS, "popytka_nachalo": 653, "opredelenie": "s_dividendami", "shkala": "kalendarnaya"}
    assert len(k["varianty"]) == 12 and sorted(p.stem for p in VAR.glob("R[0-9][0-9].json")) == IDS


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_16_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(181, 196))
    for tema in ("I06.json", "nochnoj.sila = z", "nochnoj.sila = polosa", "`okno`", "`porog`", "vyhod = otkrytie", "vyhod = bar", "09:50", "10:40",
                 "srednyaya.tip = net", "tf_signala = tf_vhoda = 10m", "sessii = osnovnaya", "po_trendu", "Семейства", "Р1–Р180", "653", "K28"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    cases = [
        ("R01", lambda m: m["S1"]["nochnoj"].__setitem__("porog", 1.5), ["S1"]),
        ("R01", lambda m: m["S2"]["nochnoj"].__setitem__("porog", 2.0), ["S2"]),
        ("R04", lambda m: m["S1"]["nochnoj"].__setitem__("porog", 2.0), ["S1"]),
        ("R04", lambda m: m["S2"]["nochnoj"].__setitem__("porog", 2.5), ["S2"]),
        ("R03", lambda m: m["S2"]["nochnoj"].__setitem__("porog", 2.0), ["S2"]),
        ("R08", lambda m: m["S1"]["nochnoj"].__setitem__("porog", 1.5), ["S1"]),
        ("R01", lambda m: m["S1"]["nochnoj"].__setitem__("sila", "polosa"), ["S1"]),
        ("R01", lambda m: m["S2"]["nochnoj"].__setitem__("sila", "z"), ["S2"]),
        ("R11", lambda m: m["S1"]["nochnoj"].__setitem__("okno", 20), ["S1"]),
        ("R11", lambda m: m["S2"]["nochnoj"].__setitem__("okno", 20), ["S2"]),
        ("R01", lambda m: m["S2"]["nochnoj"].__setitem__("okno", 60), ["S2"]),
        ("R01", lambda m: m["S1"]["nochnoj"].__setitem__("vyhod", "bar"), ["S1"]),
        ("R05", lambda m: m["S2"]["nochnoj"].__setitem__("vyhod_vremya", "10:40"), ["S2"]),
        ("R06", lambda m: m["S1"]["nochnoj"].__setitem__("vyhod_vremya", "09:50"), ["S1"]),
        ("R06", lambda m: m["S2"]["nochnoj"].__setitem__("vyhod_vremya", "11:40"), ["S2"]),
        ("R06", lambda m: m["S1"]["nochnoj"].__setitem__("vyhod", "otkrytie"), ["S1"]),
        ("R06", lambda m: m["S2"]["nochnoj"].__setitem__("vyhod_vremya", None), ["S2"]),
        ("R01", lambda m: m["S1"].__setitem__("nochnoj", None), ["S1"]),
        ("R01", lambda m: m["S1"]["vyhod"].__setitem__("max_bar", 5), ["S1"]),
        ("R01", lambda m: m["S2"]["vyhod"].__setitem__("srednyaya", {"tip": "peresechenie"}), ["S2"]),
        ("R09", lambda m: m["S1"]["rynok"].__setitem__("okno", 100), ["S1"]),
        ("R09", lambda m: m["S2"].__delitem__("rynok"), ["S2"]),
        ("R12", lambda m: m["S1"]["rynok"].__setitem__("rezhim", "nizhe"), ["S1"]),
        ("R12", lambda m: m["S2"].__delitem__("rynok"), ["S2"]),
        ("R01", lambda m: m["S2"].__setitem__("rynok", dict(RYNOK200)), ["S2"]),
        ("R10", lambda m: m["S1"].__setitem__("rynok", dict(RYNOK200)), ["S1"]),
        ("R10", lambda m: m["S1"].__setitem__("trend", {"rezhim": "net"}), ["S1"]),
        ("R10", lambda m: m["S2"]["trend"].__setitem__("okno", 150), ["S2"]),
        ("R02", lambda m: m["S2"].__setitem__("trend", dict(TREND200)), ["S2"]),
        ("R01", lambda m: m["S1"].__setitem__("tf_signala", "1d"), ["S1"]),
        ("R01", lambda m: m["S2"].__setitem__("tf_vhoda", "1h"), ["S2"]),
        ("R01", lambda m: m["S1"].__setitem__("sessii", "vse"), ["S1"]),
        ("R01", lambda m: m["S1"].__setitem__("napravleniya", "obe"), ["S1"]),
        ("R01", lambda m: m["S2"].__setitem__("vhod", {"okno": 20, "porog": 2.0}), ["S2"]),
        ("R01", lambda m: m["S1"].__setitem__("rang", {"period": "nedelya", "okno": 1, "n": 2, "sila": "z"}), ["S1"]),
        ("R01", lambda m: m["S1"].__setitem__("otbor", {"n_sil": 3, "sila": "z"}), ["S1"]),
        ("R01", lambda m: m.__setitem__("den", "fajl"), ["den"]),
        ("R01", lambda m: m.__setitem__("dividendy", False), ["dividendy"]),
        ("R01", lambda m: m.__setitem__("semejstvo", "noch_bar"), ["semejstvo"]),
        ("R01", lambda m: m.__setitem__("id", "R02"), ["id"]),
        ("R01", lambda m: m.__setitem__("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    assert sverit("R01", zag("R02"), rows) != []                                       # карточка другого варианта
