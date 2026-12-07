"""K15-15a, круг 15: 14 карточек `varianty/Q01.json … Q14.json` равны таблице и разделу «Общие» `KARTOCHKA_15.md`; все 14 вариантов читаются
загрузчиком движка (K27: блок `razryv_div`); список и два ключа карточки круга; толкования Р171… записаны; блоки S1 и S2 (без id, описания,
семейства, оговорки) не повторяют ни один прежний вариант кругов 1–14. Ожидание строится из текста карточки (разбор таблицы), не из JSON.
Счёта нет: только `variant.zagruzit`, `variant.hesh`. Мутанты: подмена min_dolya, sdvig, min_razryv, vyhod, cel, okno, max_bar, рынка, тренда,
ТФ, направлений, выхода-средней, семейства, den, dividendy, лишний ключ — ловятся."""
import copy
import dataclasses
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_15.md"
VAR = DOC / "varianty"
IDS = [f"Q{i:02d}" for i in range(1, 15)]
OGOV = "вариант закрытия дивидендного разрыва: см. оговорку KARTOCHKA_15"
SVOI = ("Q", "KARTOCHKA")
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
        if not re.match(r"^\| Q\d\d \|", ln):
            continue
        c = kletki(ln)
        assert len(c) == 3 and c[0] not in r, ln
        o = c[1]
        f = lambda pat, d: chislo(re.search(pat, o)[1]) if re.search(pat, o) else d
        vr = re.search(r"время (\d+)", o)
        s1_cel = re.search(r"S1 `cel` (\d+(?:,\d+)?)", o)
        s2_okno = re.search(r"S2 `okno` (\d+)", o)
        r[c[0]] = dict(min_dolya=f(r"`min_dolya` (\d+(?:,\d+)?)", 0.02), sdvig=int(f(r"`sdvig` (\d+)", 0)),
                       min_razryv=f(r"`min_razryv` (\d+(?:,\d+)?)", 0.5),
                       vremya=int(vr[1]) if vr else 20, cel=chislo(s1_cel[1]) if s1_cel else 1.0, okno=int(s2_okno[1]) if s2_okno else 20,
                       rynok=o.startswith("рынок:"), trend=o.startswith("тренд:"), sem=re.search(r"`(\w+)`", c[2])[1])
    return r


def ozhidanie(row, vyhod):
    """Набор правил S1 (`uroven`) или S2 (`srednyaya`) по строке карточки и разделу «Общие»: 1d/1d, длинные, тренд и рынок — нет (кроме указанных),
    выход net, время — max_bar."""
    rd = {"min_dolya": row["min_dolya"], "sdvig": row["sdvig"], "min_razryv": row["min_razryv"], "vyhod": vyhod,
          "cel": row["cel"] if vyhod == "uroven" else 1.0, "okno": row["okno"] if vyhod == "srednyaya" else 20}
    s = {"tf_signala": "1d", "tf_vhoda": "1d", "sessii": "osnovnaya", "napravleniya": "dlinnye", "razryv_div": rd,
         "trend": dict(TREND200) if row["trend"] else {"rezhim": "net"},
         "vyhod": {"srednyaya": {"tip": "net"}, "atr_okno": 14, "pauza": 0, "max_bar": row["vremya"]}, "parametry": {"rezhim": "postoyannye"}}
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
    if j.get("S1") != ozhidanie(row, "uroven"):
        bad.append("S1")
    if j.get("S2") != ozhidanie(row, "srednyaya"):
        bad.append("S2")
    if set(j) - {"id", "opisanie", "semejstvo", "ogovorka", "dividendy", "den", "S1", "S2"}:
        bad.append("lishnee")
    return bad


def test_tablica_14_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = tekst()
    assert "Попытки № 625–652 (14 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 625" in t
    assert "S1 — `vyhod = uroven`, `cel` 1,0" in t and "S2 — `vyhod = srednyaya`, `okno` 20" in t
    assert "время 20 дней; тренд — нет; рынок — нет" in t
    g = lambda k: [rows[h][k] for h in IDS]
    assert g("sem") == ["div_razryv"] * 12 + ["div_razryv_rynok", "div_razryv_trend"]
    assert g("vremya") == [20, 10, 40, 60, 40, 40, 20, 20, 20, 20, 20, 20, 40, 40]
    assert g("min_dolya") == [0.02] * 4 + [0.04, 0.06, 0.0] + [0.02] * 7
    assert g("sdvig") == [0] * 7 + [1, 3] + [0] * 5
    assert g("min_razryv") == [0.5] * 9 + [1.0, 0.0] + [0.5] * 3
    assert g("cel") == [1.0] * 11 + [0.5, 1.0, 1.0]
    assert g("okno") == [20] * 11 + [10, 20, 20]
    assert g("rynok") == [False] * 12 + [True, False]
    assert g("trend") == [False] * 13 + [True]


@pytest.mark.parametrize("hid", IDS)
def test_q_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True
    assert v.S1.tf_signala == v.S2.tf_signala == v.S1.tf_vhoda == v.S2.tf_vhoda == "1d"
    assert v.S1.napravleniya == v.S2.napravleniya == "dlinnye" and v.S1.ansambl is None
    assert v.S1.razryv_div is not None and v.S2.razryv_div is not None
    assert v.S1.razryv_div.vyhod == "uroven" and v.S2.razryv_div.vyhod == "srednyaya"


def test_osobye_stroki_po_tekstu_karty():
    z = lambda h: variant.zagruzit(VAR / f"{h}.json")
    rows = tablicy()
    for h in IDS:
        r, a, b = rows[h], z(h).S1, z(h).S2
        ra, rb = a.razryv_div, b.razryv_div
        assert (ra.min_dolya, ra.sdvig, ra.min_razryv) == (rb.min_dolya, rb.sdvig, rb.min_razryv) == (r["min_dolya"], r["sdvig"], r["min_razryv"]), h
        assert a.vyhod.max_bar == b.vyhod.max_bar == r["vremya"] and a.vyhod.srednyaya.tip == b.vyhod.srednyaya.tip == "net", h
        assert (ra.cel, rb.okno) == (r["cel"], r["okno"]), h
    assert (z("Q12").S1.razryv_div.cel, z("Q12").S1.razryv_div.okno) == (0.5, 20)
    assert (z("Q12").S2.razryv_div.okno, z("Q12").S2.razryv_div.cel) == (10, 1.0)
    assert z("Q13").S1.rynok == z("Q13").S2.rynok == variant.zagruzit(VAR / "I06.json").S1.rynok
    assert all(z(h).S1.rynok.rezhim == "net" or h == "Q13" for h in IDS) and all(z(h).S1.trend.rezhim == "net" for h in IDS if h != "Q14")
    assert z("Q14").S1.trend.rezhim == z("Q14").S2.trend.rezhim == "po_trendu" and z("Q14").S2.trend.okno == 200 and z("Q14").S1.trend.tf == "1d"
    assert all("rynok" not in zag(h)[s] for h in IDS if h != "Q13" for s in ("S1", "S2"))
    assert all("rang" not in zag(h)[s] and "vhod" not in zag(h)[s] for h in IDS for s in ("S1", "S2"))


def test_heshi_14_razlichny_i_otlichny_ot_prezhnih():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 14, sorted(h.items())
    prezhnie = [p for p in VAR.glob("*.json") if not p.stem.startswith(SVOI) and "sborka" not in json.loads(p.read_text(encoding="utf-8"))]
    chuzhie = {variant.hesh(variant.zagruzit(p)) for p in prezhnie}
    assert len(prezhnie) >= 308 and len(chuzhie) >= 308
    assert not (set(h.values()) & chuzhie)


def blok(v):
    """Правила без id, описания, семейства, оговорки: (den, dividendy, S1, S2) — нормализованно, с умолчаниями загрузчика."""
    return (v.den, v.dividendy, dataclasses.asdict(v.S1), dataclasses.asdict(v.S2))


def test_net_povtorov_prezhnih_pravil():
    prezhnie = {p.stem: blok(variant.zagruzit(p)) for p in VAR.glob("*.json") if not p.stem.startswith(SVOI) and "sborka" not in json.loads(p.read_text(encoding="utf-8"))}
    assert len(prezhnie) >= 308
    for hid in IDS:
        b = blok(variant.zagruzit(VAR / f"{hid}.json"))
        sovpali = sorted(k for k, p in prezhnie.items() if p == b)
        assert sovpali == [], (hid, sovpali)
    novye = [blok(variant.zagruzit(VAR / f"{hid}.json")) for hid in IDS]
    assert all(novye[i] != novye[j] for i in range(14) for j in range(i))
    assert all(n[2] != n[3] for n in novye)
    p14 = blok(variant.zagruzit(VAR / "P14.json"))                                    # самопроверка ловушки
    assert [k for k, p in prezhnie.items() if p == p14] == ["P14"]


def test_spisok_i_klyuchi_kartochki_kruga_15():
    k = json.loads((VAR / "KARTOCHKA_15.json").read_text(encoding="utf-8"))
    assert k == {"karta": 15, "varianty": IDS, "popytka_nachalo": 625, "opredelenie": "s_dividendami", "shkala": "kalendarnaya"}
    assert len(k["varianty"]) == 14 and sorted(p.stem for p in VAR.glob("Q[0-9][0-9].json")) == IDS


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_15_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(171, 171 + len(nomera))) and len(nomera) >= 10
    for tema in ("J09.json", "I06.json", "razryv_div.vyhod = uroven", "razryv_div.vyhod = srednyaya", "`cel`", "`okno`", "`min_dolya`", "`sdvig`",
                 "`min_razryv`", "max_bar", "srednyaya.tip = net", "tf_signala = tf_vhoda = 1d", "po_trendu", "Семейства", "Р1–Р170", "625", "K27"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    rd = lambda s: (lambda m: m[s]["razryv_div"])
    cases = [
        ("Q01", lambda m: m["S1"]["razryv_div"].__setitem__("min_dolya", 0.04), ["S1"]),
        ("Q05", lambda m: m["S2"]["razryv_div"].__setitem__("min_dolya", 0.02), ["S2"]),
        ("Q07", lambda m: m["S1"]["razryv_div"].__setitem__("min_dolya", 0.02), ["S1"]),
        ("Q08", lambda m: m["S2"]["razryv_div"].__setitem__("sdvig", 0), ["S2"]),
        ("Q09", lambda m: m["S1"]["razryv_div"].__setitem__("sdvig", 1), ["S1"]),
        ("Q10", lambda m: m["S1"]["razryv_div"].__setitem__("min_razryv", 0.5), ["S1"]),
        ("Q11", lambda m: m["S2"]["razryv_div"].__setitem__("min_razryv", 0.5), ["S2"]),
        ("Q01", lambda m: m["S1"]["razryv_div"].__setitem__("vyhod", "srednyaya"), ["S1"]),
        ("Q01", lambda m: m["S2"]["razryv_div"].__setitem__("vyhod", "uroven"), ["S2"]),
        ("Q12", lambda m: m["S1"]["razryv_div"].__setitem__("cel", 1.0), ["S1"]),
        ("Q01", lambda m: m["S1"]["razryv_div"].__setitem__("cel", 0.75), ["S1"]),
        ("Q12", lambda m: m["S2"]["razryv_div"].__setitem__("okno", 20), ["S2"]),
        ("Q12", lambda m: m["S2"]["razryv_div"].__setitem__("cel", 0.5), ["S2"]),
        ("Q01", lambda m: m["S2"]["razryv_div"].__setitem__("okno", 10), ["S2"]),
        ("Q01", lambda m: m["S1"].__setitem__("razryv_div", None), ["S1"]),
        ("Q02", lambda m: m["S1"]["vyhod"].__setitem__("max_bar", 20), ["S1"]),
        ("Q04", lambda m: m["S2"]["vyhod"].__setitem__("max_bar", 40), ["S2"]),
        ("Q01", lambda m: m["S2"]["vyhod"].__delitem__("max_bar"), ["S2"]),
        ("Q01", lambda m: m["S1"]["vyhod"].__setitem__("srednyaya", {"tip": "peresechenie"}), ["S1"]),
        ("Q13", lambda m: m["S1"]["rynok"].__setitem__("okno", 100), ["S1"]),
        ("Q13", lambda m: m["S2"].__delitem__("rynok"), ["S2"]),
        ("Q13", lambda m: m["S1"]["rynok"].__setitem__("rezhim", "nizhe"), ["S1"]),
        ("Q01", lambda m: m["S2"].__setitem__("rynok", dict(RYNOK200)), ["S2"]),
        ("Q14", lambda m: m["S1"].__setitem__("rynok", dict(RYNOK200)), ["S1"]),
        ("Q14", lambda m: m["S1"].__setitem__("trend", {"rezhim": "net"}), ["S1"]),
        ("Q14", lambda m: m["S2"]["trend"].__setitem__("okno", 150), ["S2"]),
        ("Q02", lambda m: m["S2"].__setitem__("trend", dict(TREND200)), ["S2"]),
        ("Q01", lambda m: m["S1"].__setitem__("tf_signala", "1w"), ["S1"]),
        ("Q01", lambda m: m["S2"].__setitem__("tf_vhoda", "1w"), ["S2"]),
        ("Q01", lambda m: m["S1"].__setitem__("napravleniya", "obe"), ["S1"]),
        ("Q01", lambda m: m["S2"].__setitem__("vhod", {"okno": 20, "porog": 2.0}), ["S2"]),
        ("Q01", lambda m: m["S1"].__setitem__("rang", {"period": "nedelya", "okno": 1, "n": 2, "sila": "z"}), ["S1"]),
        ("Q01", lambda m: m["S1"].__setitem__("otbor", {"n_sil": 3, "sila": "z"}), ["S1"]),
        ("Q01", lambda m: m.__setitem__("den", "fajl"), ["den"]),
        ("Q01", lambda m: m.__setitem__("dividendy", False), ["dividendy"]),
        ("Q01", lambda m: m.__setitem__("semejstvo", "div_razryv_rynok"), ["semejstvo"]),
        ("Q01", lambda m: m.__setitem__("id", "Q02"), ["id"]),
        ("Q01", lambda m: m.__setitem__("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    assert sverit("Q01", zag("Q02"), rows) != []                                       # карточка другого варианта
