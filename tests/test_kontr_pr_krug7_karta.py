"""K15-7a, круг 7: 20 карточек `varianty/G01.json … G20.json` равны таблицам и разделу «Общие» `KARTOCHKA_7.md`; все 24 варианта круга читаются загрузчиком
движка; список и два ключа карточки круга; толкования Р84… записаны. Ожидание строится из текста карточки (регулярные выражения по таблицам), не из JSON.
Счёта нет: только `variant.zagruzit` и `variant.hesh`. Мутанты: подмена окна, порога, времени, стороны, тренда, N, базы, `den`, `dividendy`, выхода, рынка,
семейства, лишний ключ — ловятся."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_7.md"
VAR = DOC / "varianty"
IDS = [f"G{i:02d}" for i in range(1, 21)]
SPISOK = ["E02", "E03", "E06", "E11"] + IDS
OGOV_DEN = "дневной вариант: см. оговорку KARTOCHKA_7"


def tekst():
    return KARTA.read_text(encoding="utf-8")


def chislo(s):
    return float(s.replace(",", "."))


def tablicy():
    """{id: dict(stor, okno, porog, vremya, trend, n, tf, sem, ...)} — из таблиц карточки."""
    t, r = tekst(), {}
    for m in re.finditer(r"^\| (G\d\d) \| (обе|длинные) \| (\d+) \| ([\d,]+) \| (\d+) \| (по тренду 200|нет) \| `(\w+)` \|$", t, re.M):          # раздел Б
        r[m[1]] = dict(stor="obe" if m[2] == "обе" else "dlinnye", okno=int(m[3]), porog=chislo(m[4]), vremya=int(m[5]),
                       trend=m[6] == "по тренду 200", n=None, tf="1d", sem=m[7])
    sem_n = re.search(r"Семейство (G\d\d)–(G\d\d): `(\w+)`", t)
    for m in re.finditer(r"^\| (G\d\d) \| ([\d,]+) \| (\d+) \|$", t, re.M):                                                              # раздел В
        r[m[1]] = dict(stor="dlinnye", okno=50, porog=chislo(m[2]), vremya=10, trend=True, n=int(m[3]), tf="1d", sem=sem_n[3])
    for m in re.finditer(r"^\| (G\d\d) \| (4h|1h) \| (\d+) \| ([\d,]+) \| (\d+) \| `(\w+)` \|$", t, re.M):                                # раздел Г
        r[m[1]] = dict(stor="dlinnye", okno=int(m[3]), porog=chislo(m[4]), vremya=int(m[5]), trend=True, n=None, tf=m[2], sem=m[6])
    for m in re.finditer(r"^\| (G19|G20) \| (.*) \| `(\w+)` \|$", t, re.M):                                                                # раздел Д
        r[m[1]] = dict(stor="dlinnye", okno=50, porog=2.0, vremya=10, trend=True, n=None, tf="1d", sem=m[3], opis=m[2])
    assert sem_n.group(1, 2) == ("G04", "G14") and sem_n[3] == "1d_otn_div_nsil"
    r["G19"]["net"] = "`vyhod.srednyaya.tip = net`" in r["G19"]["opis"]
    r["G20"]["rynok"] = re.search(r"`rynok`: `(vyshe)`, `(1d)`, (\d+)", r["G20"]["opis"]).groups()
    return r


def ozhidanie(gid, row, tip_vyhoda, sila):
    """Набор правил (S1 или S2) по строке карточки и разделу «Общие»: 1d/1d или ТФ строки, den = osnovnaya, baza = otnositelno_indeksa, тренд 1d окно 200."""
    s = {"tf_signala": row["tf"], "tf_vhoda": row["tf"], "sessii": "osnovnaya", "napravleniya": row["stor"],
         "vhod": {"okno": row["okno"], "porog": row["porog"], "razvorot": False, "baza": "otnositelno_indeksa"},
         "trend": {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False} if row["trend"] else {"rezhim": "net"},
         "vyhod": {"srednyaya": {"tip": "z", "z": 0.5} if tip_vyhoda == "z" else {"tip": tip_vyhoda}, "atr_okno": 14, "pauza": 0, "max_bar": row["vremya"]},
         "parametry": {"rezhim": "postoyannye"}}
    if row.get("rynok"):
        s["rynok"] = {"rezhim": row["rynok"][0], "tf": row["rynok"][1], "okno": int(row["rynok"][2])}
    if row["n"]:
        s["otbor"] = {"n_sil": row["n"], "sila": sila}
    return s


def zag(gid, papka=VAR):
    return json.loads((papka / f"{gid}.json").read_text(encoding="utf-8"))


def sverit(gid, j, rows):
    """Список расхождений карточки j (dict) с ожиданием из таблицы карточки. Пусто — равна."""
    row, bad = rows[gid], []
    if j.get("id") != gid:
        bad.append("id")
    if j.get("semejstvo") != row["sem"]:
        bad.append("semejstvo")
    if j.get("ogovorka") != (OGOV_DEN if row["tf"] == "1d" else ""):
        bad.append("ogovorka")
    op = j.get("opisanie", "")
    if gid not in op or "`den = osnovnaya`" not in op or row["sem"] not in op:
        bad.append("opisanie")
    if j.get("den") != "osnovnaya":
        bad.append("den")
    if j.get("dividendy") is not True:
        bad.append("dividendy")
    row = dict(row, net=row.get("net"))
    tip2 = "peresechenie"
    tip1 = "z"
    if gid == "G19":
        assert row["net"] is True
        tip1 = tip2 = "net"
    if j.get("S1") != ozhidanie(gid, row, tip1, "z"):
        bad.append("S1")
    if j.get("S2") != ozhidanie(gid, row, tip2, "vyhod"):
        bad.append("S2")
    if set(j) - {"id", "opisanie", "semejstvo", "ogovorka", "dividendy", "den", "S1", "S2"}:
        bad.append("lishnee")
    return bad


def test_tablica_20_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = tekst()
    assert "Попытки № 297–344 (24 варианта × 2 исполнения)" in t and "`popytka_nachalo` 297" in t
    assert {rows[g]["sem"] for g in ("G01", "G02")} == {"1d_otn_div_obe"}
    assert {rows[g]["sem"] for g in ("G03", "G19", "G20")} == {"1d_otn_div"}
    assert {rows[g]["sem"] for g in IDS[3:14]} == {"1d_otn_div_nsil"}
    assert {rows[g]["sem"] for g in ("G15", "G16")} == {"4h_otn_div"} and {rows[g]["sem"] for g in ("G17", "G18")} == {"1h_otn_div"}
    assert [rows[g]["n"] for g in IDS[3:14]] == [2, 3, 5, 8, 2, 3, 5, 2, 3, 5, 8]
    assert [rows[g]["porog"] for g in IDS[3:14]] == [2.0] * 4 + [1.5] * 3 + [1.0] * 4
    assert [(rows[g]["tf"], rows[g]["okno"], rows[g]["porog"], rows[g]["vremya"]) for g in IDS[14:18]] == [
        ("4h", 50, 2.0, 30), ("4h", 100, 2.5, 30), ("1h", 100, 2.5, 90), ("1h", 200, 3.0, 90)]
    assert rows["G19"]["net"] is True and rows["G20"]["rynok"] == ("vyshe", "1d", "200")


@pytest.mark.parametrize("gid", IDS)
def test_g_ravny_tablice_karty(gid):
    assert sverit(gid, zag(gid), tablicy()) == [], gid


@pytest.mark.parametrize("vid", SPISOK)
def test_zagruzka_dvizhkom(vid):
    v = variant.zagruzit(VAR / f"{vid}.json")
    assert v.id == vid and v.den == "osnovnaya"
    if vid.startswith("G"):
        assert v.dividendy is True and v.S1.vhod.baza == v.S2.vhod.baza == "otnositelno_indeksa"
        assert v.S1.tf_signala == v.S1.tf_vhoda == v.S2.tf_signala == v.S2.tf_vhoda


def test_osobye_stroki_po_tekstu_karty():
    z = lambda e: variant.zagruzit(VAR / f"{e}.json")
    assert z("G01").S1.napravleniya == "obe" and z("G01").S1.trend.okno == 200 and z("G02").S2.trend.rezhim == "net"
    assert z("G03").S1.napravleniya == "dlinnye" and z("G03").S1.trend.rezhim == "net"
    assert (z("G04").S1.otbor.n_sil, z("G04").S1.otbor.sila, z("G04").S2.otbor.sila) == (2, "z", "vyhod")
    assert (z("G14").S1.vhod.porog, z("G14").S1.otbor.n_sil) == (1.0, 8)
    assert (z("G15").S1.tf_vhoda, z("G15").S1.vyhod.max_bar, z("G15").S1.trend.tf) == ("4h", 30, "1d")
    assert (z("G18").S2.tf_vhoda, z("G18").S2.vhod.okno, z("G18").S2.vhod.porog, z("G18").S2.vyhod.max_bar) == ("1h", 200, 3.0, 90)
    assert z("G19").S1.vyhod.srednyaya.tip == z("G19").S2.vyhod.srednyaya.tip == "net" and z("G19").S1.vyhod.max_bar == 10
    assert z("G20").S1.rynok.rezhim == z("G20").S2.rynok.rezhim == "vyshe" and z("G20").S1.rynok.okno == 200
    assert all(z(g).S1.rynok.rezhim == "net" for g in IDS if g != "G20")


def test_heshi_20_razlichny_i_otlichny_ot_e():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in SPISOK}
    assert len({h[g] for g in IDS}) == 20
    assert not ({h[g] for g in IDS} & {h[e] for e in ("E02", "E03", "E06", "E11")})
    assert len(set(h.values())) == 24


def test_spisok_i_klyuchi_kartochki_kruga_7():
    k = json.loads((VAR / "KARTOCHKA_7.json").read_text(encoding="utf-8"))
    assert k == {"karta": 7, "varianty": SPISOK, "popytka_nachalo": 297, "opredelenie": "s_dividendami", "shkala": "kalendarnaya"}
    assert list(k["varianty"]) == ["E02", "E03", "E06", "E11"] + IDS and len(k["varianty"]) == 24
    assert sorted(p.stem for p in VAR.glob("G[0-9][0-9].json")) == IDS


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_7_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(84, 84 + len(nomera))) and len(nomera) >= 10
    for tema in ("Обе стороны", "Отбор N", "ниже 2,0", "max_bar", "den = osnovnaya", "G19", "net", "G20", "Семейства",
                 "K14", "Р1–Р83"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    j = zag("G05")
    assert sverit("G05", j, rows) == []
    cases = [
        ("G05", lambda m: m["S1"]["vhod"].__setitem__("okno", 20), ["S1"]),
        ("G05", lambda m: m["S2"]["vhod"].__setitem__("porog", 2.5), ["S2"]),
        ("G05", lambda m: m["S1"]["vyhod"].__setitem__("max_bar", 5), ["S1"]),
        ("G05", lambda m: m["S2"]["otbor"].__setitem__("n_sil", 2), ["S2"]),
        ("G05", lambda m: m["S1"]["otbor"].__setitem__("sila", "vyhod"), ["S1"]),
        ("G05", lambda m: m["S1"].__setitem__("napravleniya", "obe"), ["S1"]),
        ("G05", lambda m: m["S2"]["trend"].__setitem__("rezhim", "net"), ["S2"]),
        ("G05", lambda m: m["S1"]["vhod"].__setitem__("baza", "cena"), ["S1"]),
        ("G05", lambda m: m.__setitem__("den", "fajl"), ["den"]),
        ("G05", lambda m: m.__setitem__("dividendy", False), ["dividendy"]),
        ("G05", lambda m: m.__delitem__("dividendy"), ["dividendy"]),
        ("G05", lambda m: m.__setitem__("semejstvo", "1d_otn_div"), ["semejstvo"]),
        ("G05", lambda m: m.__setitem__("id", "G06"), ["id"]),
        ("G05", lambda m: m.__setitem__("lishnee", 1), ["lishnee"]),
        ("G05", lambda m: m["S1"]["vyhod"]["srednyaya"].__setitem__("tip", "net"), ["S1"]),
        ("G05", lambda m: m["S1"]["trend"].__setitem__("okno", 150), ["S1"]),
        ("G05", lambda m: m["S2"].__setitem__("tf_vhoda", "4h"), ["S2"]),
        ("G17", lambda m: m["S1"].__setitem__("tf_signala", "4h"), ["S1"]),
        ("G17", lambda m: m["S2"]["vyhod"].__setitem__("max_bar", 30), ["S2"]),
        ("G17", lambda m: m.__setitem__("ogovorka", OGOV_DEN), ["ogovorka"]),
        ("G01", lambda m: m["S2"].__setitem__("napravleniya", "dlinnye"), ["S2"]),
        ("G02", lambda m: m["S1"].__setitem__("trend", {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False}), ["S1"]),
        ("G19", lambda m: m["S2"]["vyhod"].__setitem__("srednyaya", {"tip": "peresechenie"}), ["S2"]),
        ("G19", lambda m: m["S1"]["vyhod"].__setitem__("srednyaya", {"tip": "z", "z": 0.5}), ["S1"]),
        ("G20", lambda m: m["S1"].__delitem__("rynok"), ["S1"]),
        ("G20", lambda m: m["S2"]["rynok"].__setitem__("rezhim", "nizhe"), ["S2"]),
        ("G03", lambda m: m["S1"]["trend"].__setitem__("rezhim", "po_trendu"), ["S1"]),
    ]
    for gid, mut, want in cases:
        m = copy.deepcopy(zag(gid))
        assert sverit(gid, m, rows) == []
        mut(m)
        assert sverit(gid, m, rows) == want, (gid, want)
    assert sverit("G05", zag("G06"), rows) != []                                      # карточка другого варианта
