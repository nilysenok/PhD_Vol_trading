"""K15-14a, круг 14: 14 карточек `varianty/P01.json … P14.json` равны таблице и разделу «Общие» `KARTOCHKA_14.md`; все 14 вариантов читаются
загрузчиком движка (K25: блок `rang`); список и два ключа карточки круга; толкования Р159… записаны; блоки S1 и S2 (без id, описания,
семейства, оговорки) не повторяют ни один прежний вариант кругов 1–13 с тем же `den` и `dividendy`. Ожидание строится из текста карточки
(разбор таблицы), не из JSON. Счёта нет: только `variant.zagruzit`, `variant.hesh`. Мутанты: подмена N, недель, порога, max_bar, оценки,
окна оценки, фильтра рынка, тренда, выхода, ТФ, направлений, семейства, den, dividendy, лишний ключ — ловятся."""
import copy
import dataclasses
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_14.md"
VAR = DOC / "varianty"
IDS = [f"P{i:02d}" for i in range(1, 15)]
OGOV = "ранговый вариант: см. оговорку KARTOCHKA_14"
SVOI = ("P", "KARTOCHKA")
TREND200 = {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False}


def rynok_okna(okno):
    return {"rezhim": "vyshe", "tf": "1d", "okno": okno}


def tekst():
    return KARTA.read_text(encoding="utf-8")


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", "."))


def tablicy():
    """{id: dict(...)} — из таблицы раздела «Варианты» карточки: N, недель, прочее (рынок, max_bar, тренд, порог), семейство."""
    razdel = tekst().split("\n## Варианты\n")[1].split("\n## Шаги")[0]
    r = {}
    for ln in razdel.split("\n"):
        if not re.match(r"^\| P\d\d \|", ln):
            continue
        c = kletki(ln)
        assert len(c) == 5 and c[0] not in r, ln
        pr = c[3]
        okno_r = 200
        if pr.startswith("рынок: индекс выше"):
            okno_r = int(re.search(r"выше (\d+)-дневной", pr)[1])
        elif pr.startswith("рынок "):
            okno_r = int(pr.split()[1])
        mb = re.search(r"`max_bar` (\d+)", pr)
        pg = re.search(r"`porog` ([\d,]+)", pr)
        r[c[0]] = dict(n=int(c[1]), nedel=int(c[2]), rynok=None if "без фильтра рынка" in pr else okno_r,
                       trend="+ тренд" in pr, max_bar=int(mb[1]) if mb else None, porog=chislo(pg[1]) if pg else None,
                       sem=re.search(r"`(\w+)`", c[4])[1])
    return r


def ozhidanie(row, sila):
    """Набор правил S1 (`z`, 60) или S2 (`polosa`, 20) по строке карточки и разделу «Общие»: 1d/1d, длинные, тренд — нет (кроме «+ тренд»),
    рынок vyshe 1d 200 (кроме указанного), выход net, max_bar — нет (кроме указанного), порог — нет (кроме указанного)."""
    vyhod = {"srednyaya": {"tip": "net"}, "atr_okno": 14, "pauza": 0}
    if row["max_bar"]:
        vyhod["max_bar"] = row["max_bar"]
    s = {"tf_signala": "1d", "tf_vhoda": "1d", "sessii": "osnovnaya", "napravleniya": "dlinnye",
         "rang": {"period": "nedelya", "okno": row["nedel"], "n": row["n"], "sila": sila, "sila_okno": 60 if sila == "z" else 20,
                  "porog": row["porog"]},
         "trend": dict(TREND200) if row["trend"] else {"rezhim": "net"}, "vyhod": vyhod, "parametry": {"rezhim": "postoyannye"}}
    if row["rynok"]:
        s["rynok"] = rynok_okna(row["rynok"])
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


def test_tablica_14_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = tekst()
    assert "Попытки № 597–624 (14 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 597" in t
    assert "`den = osnovnaya`" in t and "S1 — `sila = z`, `sila_okno` 60; S2 — `sila = polosa`, `sila_okno` 20" in t
    assert "`rynok`: `vyshe`, `1d`, 200; тренд — нет; выход — следующий отбор" in t
    g = lambda k: [rows[h][k] for h in IDS]
    assert g("sem") == ["rang_rynok_div"] * 8 + ["rang_rynok_vremya_div", "rang_rynok_trend_div"] + ["rang_rynok_porog_div"] * 3 + ["rang_div"]
    assert g("n") == [2, 3, 4, 5, 3, 3, 3, 3, 3, 3, 3, 5, 2, 3]
    assert g("nedel") == [1, 1, 1, 1, 2, 4, 1, 1, 1, 1, 1, 1, 1, 1]
    assert g("rynok") == [200] * 6 + [50, 100, 200, 200, 200, 200, 200, None]
    assert g("max_bar") == [None] * 8 + [3] + [None] * 5
    assert g("trend") == [False] * 9 + [True] + [False] * 4
    assert g("porog") == [None] * 10 + [1.0, 1.0, 1.5, None]


@pytest.mark.parametrize("hid", IDS)
def test_p_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True
    assert v.S1.tf_signala == v.S2.tf_signala == v.S1.tf_vhoda == v.S2.tf_vhoda == "1d"
    assert v.S1.napravleniya == v.S2.napravleniya == "dlinnye" and v.S1.ansambl is None
    assert v.S1.rang is not None and v.S2.rang is not None


def test_osobye_stroki_po_tekstu_karty():
    z = lambda h: variant.zagruzit(VAR / f"{h}.json")
    rows = tablicy()
    for h in IDS:
        r, a, b = rows[h], z(h).S1, z(h).S2
        assert (a.rang.n, a.rang.okno, a.rang.porog) == (b.rang.n, b.rang.okno, b.rang.porog) == (r["n"], r["nedel"], r["porog"]), h
        assert (a.rang.sila, a.rang.sila_okno, b.rang.sila, b.rang.sila_okno) == ("z", 60, "polosa", 20), h
        assert a.rang.period == b.rang.period == "nedelya" and a.vyhod.srednyaya.tip == b.vyhod.srednyaya.tip == "net", h
        assert not a.vyhod.max_bar if r["max_bar"] is None else a.vyhod.max_bar == b.vyhod.max_bar == r["max_bar"], h
    assert z("P09").S1.vyhod.max_bar == 3
    assert all(z(h).S1.trend.rezhim == "net" for h in IDS if h != "P10")
    assert z("P10").S1.trend.rezhim == z("P10").S2.trend.rezhim == "po_trendu" and z("P10").S2.trend.okno == 200 and z("P10").S1.trend.tf == "1d"
    assert "rynok" not in zag("P14")["S1"] and "rynok" not in zag("P14")["S2"] and z("P14").S1.rynok == z("P14").S2.rynok
    assert [z(h).S1.rynok.okno for h in IDS if h != "P14"] == [200] * 6 + [50, 100, 200, 200, 200, 200, 200]
    assert all(z(h).S1.rynok.rezhim == "vyshe" and z(h).S2.rynok.tf == "1d" for h in IDS if h != "P14")
    assert all(zag(h)["S1"]["rang"]["sila_okno"] == 60 and zag(h)["S2"]["rang"]["okno"] == zag(h)["S1"]["rang"]["okno"] for h in IDS)


def test_heshi_14_razlichny_i_otlichny_ot_prezhnih():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 14, sorted(h.items())
    prezhnie = [p for p in VAR.glob("*.json") if not p.stem.startswith(SVOI) and "sborka" not in json.loads(p.read_text(encoding="utf-8"))]
    chuzhie = {variant.hesh(variant.zagruzit(p)) for p in prezhnie}
    assert len(prezhnie) >= 294 and len(chuzhie) >= 294
    assert not (set(h.values()) & chuzhie)


def blok(v):
    """Правила без id, описания, семейства, оговорки: (den, dividendy, S1, S2) — нормализованно, с умолчаниями загрузчика."""
    return (v.den, v.dividendy, dataclasses.asdict(v.S1), dataclasses.asdict(v.S2))


def test_net_povtorov_prezhnih_pravil():
    prezhnie = {p.stem: blok(variant.zagruzit(p)) for p in VAR.glob("*.json") if not p.stem.startswith(SVOI) and "sborka" not in json.loads(p.read_text(encoding="utf-8"))}
    assert len(prezhnie) >= 294
    for hid in IDS:
        b = blok(variant.zagruzit(VAR / f"{hid}.json"))
        sovpali = sorted(k for k, p in prezhnie.items() if p == b)
        assert sovpali == [], (hid, sovpali)
    novye = [blok(variant.zagruzit(VAR / f"{hid}.json")) for hid in IDS]
    assert all(novye[i] != novye[j] for i in range(14) for j in range(i))
    assert all(n[2] != n[3] for n in novye)
    n16 = blok(variant.zagruzit(VAR / "N16.json"))                                    # самопроверка ловушки
    assert [k for k, p in prezhnie.items() if p == n16] == ["N16"]


def test_spisok_i_klyuchi_kartochki_kruga_14():
    k = json.loads((VAR / "KARTOCHKA_14.json").read_text(encoding="utf-8"))
    assert k == {"karta": 14, "varianty": IDS, "popytka_nachalo": 597, "opredelenie": "s_dividendami", "shkala": "kalendarnaya"}
    assert len(k["varianty"]) == 14 and sorted(p.stem for p in VAR.glob("P[0-9][0-9].json")) == IDS


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_14_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(159, 159 + len(nomera))) and len(nomera) >= 10
    for tema in ("J09.json", "I06.json", "rang.sila = z", "rang.sila = polosa", "`sila_okno` 60", "`sila_okno` 20", "rang.n", "rang.okno",
                 "rang.porog", "srednyaya.tip = net", "tf_signala = tf_vhoda = 1d", "max_bar = 3", "po_trendu", "без блока", "блока `rynok` нет",
                 "Семейства", "Р1–Р158", "597", "K25", "nedelya"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    cases = [
        ("P01", lambda m: m["S1"]["rang"].__setitem__("n", 3), ["S1"]),
        ("P04", lambda m: m["S2"]["rang"].__setitem__("n", 4), ["S2"]),
        ("P05", lambda m: m["S1"]["rang"].__setitem__("okno", 1), ["S1"]),
        ("P06", lambda m: m["S2"]["rang"].__setitem__("okno", 1), ["S2"]),
        ("P01", lambda m: m["S1"]["rang"].__setitem__("sila", "polosa"), ["S1"]),
        ("P01", lambda m: m["S2"]["rang"].__setitem__("sila", "z"), ["S2"]),
        ("P01", lambda m: m["S1"]["rang"].__setitem__("sila_okno", 20), ["S1"]),
        ("P01", lambda m: m["S2"]["rang"].__setitem__("sila_okno", 60), ["S2"]),
        ("P01", lambda m: m["S1"]["rang"].__setitem__("porog", 1.0), ["S1"]),
        ("P11", lambda m: m["S2"]["rang"].__setitem__("porog", None), ["S2"]),
        ("P13", lambda m: m["S1"]["rang"].__setitem__("porog", 1.0), ["S1"]),
        ("P12", lambda m: m["S2"]["rang"].__setitem__("porog", 1.5), ["S2"]),
        ("P01", lambda m: m["S1"]["rang"].__setitem__("period", "mesyac"), ["S1"]),
        ("P01", lambda m: m["S2"].__setitem__("rang", None), ["S2"]),
        ("P09", lambda m: m["S1"]["vyhod"].__setitem__("max_bar", 5), ["S1"]),
        ("P09", lambda m: m["S2"]["vyhod"].__delitem__("max_bar"), ["S2"]),
        ("P01", lambda m: m["S1"]["vyhod"].__setitem__("max_bar", 3), ["S1"]),
        ("P01", lambda m: m["S2"]["vyhod"].__setitem__("srednyaya", {"tip": "peresechenie"}), ["S2"]),
        ("P01", lambda m: m["S1"]["vyhod"].__setitem__("srednyaya", {"tip": "z", "z": 0.5}), ["S1"]),
        ("P07", lambda m: m["S1"]["rynok"].__setitem__("okno", 200), ["S1"]),
        ("P08", lambda m: m["S2"]["rynok"].__setitem__("okno", 50), ["S2"]),
        ("P01", lambda m: m["S1"]["rynok"].__setitem__("rezhim", "nizhe"), ["S1"]),
        ("P01", lambda m: m["S2"]["rynok"].__setitem__("tf", "1w"), ["S2"]),
        ("P01", lambda m: m["S1"].__delitem__("rynok"), ["S1"]),
        ("P14", lambda m: m["S2"].__setitem__("rynok", rynok_okna(200)), ["S2"]),
        ("P14", lambda m: m["S1"].__setitem__("rynok", rynok_okna(200)), ["S1"]),
        ("P10", lambda m: m["S1"].__setitem__("trend", {"rezhim": "net"}), ["S1"]),
        ("P10", lambda m: m["S2"]["trend"].__setitem__("okno", 150), ["S2"]),
        ("P02", lambda m: m["S2"].__setitem__("trend", dict(TREND200)), ["S2"]),
        ("P01", lambda m: m["S1"].__setitem__("tf_signala", "1w"), ["S1"]),
        ("P01", lambda m: m["S2"].__setitem__("tf_vhoda", "1w"), ["S2"]),
        ("P01", lambda m: m["S1"].__setitem__("napravleniya", "obe"), ["S1"]),
        ("P01", lambda m: m["S2"]["vhod"] if False else m["S2"].__setitem__("vhod", {"okno": 20, "porog": 2.0}), ["S2"]),
        ("P01", lambda m: m["S1"].__setitem__("otbor", {"n_sil": 3, "sila": "z"}), ["S1"]),
        ("P01", lambda m: m["S1"].__setitem__("dop", {"rezhim_vol_max": 1.0}), ["S1"]),
        ("P01", lambda m: m.__setitem__("den", "fajl"), ["den"]),
        ("P01", lambda m: m.__setitem__("dividendy", False), ["dividendy"]),
        ("P01", lambda m: m.__setitem__("semejstvo", "rang_div"), ["semejstvo"]),
        ("P01", lambda m: m.__setitem__("id", "P02"), ["id"]),
        ("P01", lambda m: m.__setitem__("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    assert sverit("P01", zag("P02"), rows) != []                                       # карточка другого варианта
