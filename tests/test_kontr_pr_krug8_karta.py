"""K15-8a, круг 8: 28 карточек `varianty/H01.json … H28.json` равны таблицам и разделу «Общие» `KARTOCHKA_8.md`; все 28 вариантов читаются загрузчиком
движка; список и два ключа карточки круга; толкования Р95… записаны. Ожидание строится из текста карточки (разбор таблиц), не из JSON.
Счёта нет: только `variant.zagruzit` и `variant.hesh`. Мутанты: подмена окна, порога, времени, стороны, тренда, базы, группировки, beta_okno,
cena_z, отбора, выхода, семейства, den, dividendy, лишний ключ — ловятся."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_8.md"
VAR = DOC / "varianty"
IDS = [f"H{i:02d}" for i in range(1, 29)]
OGOV_DEN = "дневной вариант: см. оговорку KARTOCHKA_8"
BAZY = ("otnositelno_indeksa", "ostatok_beta", "otnositelno_gruppy", "dohodnost", "dohodnost_otn")


def tekst():
    return KARTA.read_text(encoding="utf-8")


def chislo(s):
    return float(s.replace(",", "."))


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def tablicy():
    """{id: dict(...)} — из таблиц раздела «Варианты» карточки (по заголовкам блоков и строкам)."""
    t = tekst()
    razdel = "\n" + t.split("\n## Варианты\n")[1].split("\n## Шаги")[0]
    r = {}
    for blok in razdel.split("\n### ")[1:]:
        zag_, *strok = blok.split("\n")
        sem = re.search(r"семейство `(\w+)`", zag_)[1]
        bk = re.findall(r"`(\w+)`", zag_.split("семейство")[0])
        for ln in strok:
            if not re.match(r"^\| H\d\d \|", ln):
                continue
            c = kletki(ln)
            row = dict(sem=sem, stor="dlinnye", trend=True, n=None, cena=None, beta=None, gruppy=None, baza=None)
            if zag_.startswith("А."):                                           # id | окно | порог | время | отличие
                row.update(baza=bk[0], beta=int(re.search(r"`beta_okno` (\d+)", zag_)[1]), okno=int(c[1]), porog=chislo(c[2]), vremya=int(c[3]))
                row["trend"] = c[4] != "без тренда"
                row["stor"] = "obe" if c[4] == "обе стороны" else "dlinnye"
            elif zag_.startswith("Б."):
                row.update(baza=bk[0], gruppy=bk[1], okno=int(c[1]), porog=chislo(c[2]), vremya=int(c[3]))
                row["trend"] = c[4] != "без тренда"
                row["stor"] = "obe" if c[4] == "обе стороны" else "dlinnye"
            elif zag_.startswith("В."):                                         # id | стороны | окно | порог | время | тренд
                row.update(baza=bk[0], gruppy=bk[1], stor="obe" if c[1] == "обе" else "dlinnye", okno=int(c[2]), porog=chislo(c[3]),
                           vremya=int(c[4]), trend=c[5] == "по тренду 200")
            elif zag_.startswith("Г."):                                         # id | база | окно | порог | время | cena_z
                b = re.findall(r"`(\w+)`", c[1])
                m = re.fullmatch(r"окно (\d+), порог ([\d,]+)", c[5])
                row.update(baza=b[0], gruppy=b[1] if len(b) > 1 else None, okno=int(c[2]), porog=chislo(c[3]), vremya=int(c[4]),
                           cena=(int(m[1]), chislo(m[2])))
            else:                                                               # Д: id | база | окно σ | порог | время | тренд | отбор
                assert zag_.startswith("Д."), zag_
                row.update(baza=re.fullmatch(r"`(\w+)`", c[1])[1], okno=int(c[2]), porog=chislo(c[3]), vremya=int(c[4]),
                           trend=c[5] == "по тренду 200", n=2 if c[6] == "2 сильнейших" else None, net=True)
            assert c[0] not in r
            r[c[0]] = row
    return r


def ozhidanie(row, tip_vyhoda, sila):
    """Набор правил (S1 или S2) по строке карточки и разделу «Общие»: 1d/1d, den = osnovnaya, тренд 1d окно 200."""
    vhod = {"okno": row["okno"], "porog": row["porog"], "razvorot": False, "baza": row["baza"]}
    if row["beta"]:
        vhod["beta_okno"] = row["beta"]
    if row["gruppy"]:
        vhod["gruppy"] = row["gruppy"]
    s = {"tf_signala": "1d", "tf_vhoda": "1d", "sessii": "osnovnaya", "napravleniya": row["stor"], "vhod": vhod,
         "trend": {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False} if row["trend"] else {"rezhim": "net"},
         "vyhod": {"srednyaya": {"tip": "z", "z": 0.5} if tip_vyhoda == "z" else {"tip": tip_vyhoda}, "atr_okno": 14, "pauza": 0, "max_bar": row["vremya"]},
         "parametry": {"rezhim": "postoyannye"}}
    if row["cena"]:
        s["dop"] = {"cena_z": {"okno": row["cena"][0], "porog": row["cena"][1]}}
    if row["n"]:
        s["otbor"] = {"n_sil": row["n"], "sila": sila}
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
    if j.get("ogovorka") != OGOV_DEN:
        bad.append("ogovorka")
    op = j.get("opisanie", "")
    if hid not in op or "`den = osnovnaya`" not in op or row["sem"] not in op:
        bad.append("opisanie")
    if j.get("den") != "osnovnaya":
        bad.append("den")
    if j.get("dividendy") is not True:
        bad.append("dividendy")
    tip1, tip2 = ("net", "net") if row.get("net") else ("z", "peresechenie")
    if j.get("S1") != ozhidanie(row, tip1, "z"):
        bad.append("S1")
    if j.get("S2") != ozhidanie(row, tip2, "vyhod"):
        bad.append("S2")
    if set(j) - {"id", "opisanie", "semejstvo", "ogovorka", "dividendy", "den", "S1", "S2"}:
        bad.append("lishnee")
    return bad


def test_tablica_28_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = tekst()
    assert "Попытки № 345–400 (28 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 345" in t
    assert "`den = osnovnaya`" in t and "выход S1 `z` при |z| < 0,5, S2 `peresechenie`" in t and "тренд `po_trendu`, 1d, 200" in t
    sem = lambda a, b: {rows[f"H{i:02d}"]["sem"] for i in range(a, b + 1)}
    assert sem(1, 6) == {"1d_beta_div"} and sem(7, 12) == {"1d_otrasl_div"} and sem(13, 16) == {"1d_pary_div"}
    assert sem(17, 20) == {"1d_otn_cena_div"} and sem(21, 28) == {"1d_padenie_div"}
    assert [rows[h]["okno"] for h in IDS[:6]] == [50, 50, 20, 100, 50, 50] and [rows[h]["vremya"] for h in IDS[:6]] == [5, 10, 5, 10, 5, 5]
    assert [rows[h]["trend"] for h in IDS[:6]] == [True] * 4 + [False, True] and rows["H06"]["stor"] == "obe"
    assert [rows[h]["stor"] for h in IDS[12:16]] == ["obe", "obe", "obe", "dlinnye"] and [rows[h]["vremya"] for h in IDS[12:16]] == [10, 5, 20, 10]
    assert [rows[h]["cena"] for h in IDS[16:20]] == [(20, 1.0), (20, 2.0), (20, 1.0), (20, 1.0)] and rows["H20"]["gruppy"] == "otrasli"
    assert [rows[h]["baza"] for h in IDS[20:28]] == ["dohodnost"] * 5 + ["dohodnost_otn"] * 2 + ["dohodnost"]
    assert [rows[h]["porog"] for h in IDS[20:28]] == [2.5, 2.5, 2.5, 3.0, 2.5, 2.5, 2.5, 2.0]
    assert [rows[h]["vremya"] for h in IDS[20:28]] == [1, 3, 5, 3, 3, 3, 5, 3] and [rows[h]["n"] for h in IDS[20:28]] == [None] * 7 + [2]
    assert [rows[h]["trend"] for h in IDS[20:28]] == [True] * 4 + [False] + [True] * 3
    assert all(rows[h]["beta"] == 250 for h in IDS[:6]) and all(rows[h]["baza"] in BAZY for h in IDS)


@pytest.mark.parametrize("hid", IDS)
def test_h_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True
    assert v.S1.tf_signala == v.S1.tf_vhoda == v.S2.tf_signala == v.S2.tf_vhoda == "1d"
    assert v.S1.vhod.baza == v.S2.vhod.baza and v.S1.vhod.gruppy == v.S2.vhod.gruppy and v.S1.dop.cena_z == v.S2.dop.cena_z


def test_osobye_stroki_po_tekstu_karty():
    z = lambda h: variant.zagruzit(VAR / f"{h}.json")
    assert (z("H01").S1.vhod.baza, z("H01").S1.vhod.beta_okno, z("H06").S2.napravleniya, z("H05").S1.trend.rezhim) == ("ostatok_beta", 250, "obe", "net")
    assert (z("H09").S2.vhod.okno, z("H10").S1.vyhod.max_bar, z("H11").S2.trend.rezhim) == (20, 10, "net")
    assert (z("H07").S1.vhod.gruppy, z("H13").S2.vhod.gruppy, z("H16").S1.napravleniya, z("H16").S1.trend.okno) == ("otrasli", "pary", "dlinnye", 200)
    assert (z("H15").S1.vhod.okno, z("H15").S1.vyhod.max_bar, z("H14").S1.napravleniya) == (100, 20, "obe")
    assert (z("H18").S1.dop.cena_z.porog, z("H20").S2.dop.cena_z.okno, z("H20").S2.vhod.baza) == (2.0, 20, "otnositelno_gruppy")
    assert z("H21").S1.vyhod.max_bar == 1 and z("H24").S2.vhod.porog == 3.0 and z("H26").S1.vhod.baza == "dohodnost_otn"
    assert all(z(h).S1.vyhod.srednyaya.tip == z(h).S2.vyhod.srednyaya.tip == "net" for h in IDS[20:])
    assert (z("H28").S1.otbor.n_sil, z("H28").S1.otbor.sila, z("H28").S2.otbor.sila, z("H28").S1.vhod.porog) == (2, "z", "vyhod", 2.0)
    assert all(z(h).S1.dop.cena_z is None for h in IDS if h not in ("H17", "H18", "H19", "H20"))


def test_heshi_28_razlichny_i_otlichny_ot_e_i_g():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 28
    chuzhie = {variant.hesh(variant.zagruzit(p)) for p in VAR.glob("[EG]*.json")}
    assert len(chuzhie) >= 24 and not (set(h.values()) & chuzhie)


def test_spisok_i_klyuchi_kartochki_kruga_8():
    k = json.loads((VAR / "KARTOCHKA_8.json").read_text(encoding="utf-8"))
    assert k == {"karta": 8, "varianty": IDS, "popytka_nachalo": 345, "opredelenie": "s_dividendami", "shkala": "kalendarnaya"}
    assert len(k["varianty"]) == 28 and sorted(p.stem for p in VAR.glob("H[0-9][0-9].json")) == IDS


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_8_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(95, 95 + len(nomera))) and len(nomera) >= 8
    for tema in ("Выход у блока Д", "tip = net", "«Обе стороны» в парах", "dohodnost", "2 сильнейших", "cena_z", "Семейства", "H16",
                 "beta_okno", "K21", "Р1–Р94"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    cases = [
        ("H01", lambda m: m["S1"]["vhod"].__setitem__("okno", 20), ["S1"]),
        ("H01", lambda m: m["S2"]["vhod"].__setitem__("porog", 2.5), ["S2"]),
        ("H01", lambda m: m["S1"]["vyhod"].__setitem__("max_bar", 10), ["S1"]),
        ("H01", lambda m: m["S1"]["vhod"].__setitem__("beta_okno", 125), ["S1"]),
        ("H01", lambda m: m["S2"]["vhod"].__setitem__("baza", "otnositelno_indeksa"), ["S2"]),
        ("H01", lambda m: m["S1"].__setitem__("napravleniya", "obe"), ["S1"]),
        ("H01", lambda m: m["S2"]["trend"].__setitem__("rezhim", "net"), ["S2"]),
        ("H01", lambda m: m["S2"]["trend"].__setitem__("okno", 150), ["S2"]),
        ("H01", lambda m: m.__setitem__("den", "fajl"), ["den"]),
        ("H01", lambda m: m.__setitem__("dividendy", False), ["dividendy"]),
        ("H01", lambda m: m.__delitem__("dividendy"), ["dividendy"]),
        ("H01", lambda m: m.__setitem__("semejstvo", "1d_otrasl_div"), ["semejstvo"]),
        ("H01", lambda m: m.__setitem__("id", "H02"), ["id"]),
        ("H01", lambda m: m.__setitem__("lishnee", 1), ["lishnee"]),
        ("H01", lambda m: m.__setitem__("ogovorka", ""), ["ogovorka"]),
        ("H05", lambda m: m["S1"].__setitem__("trend", {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False}), ["S1"]),
        ("H07", lambda m: m["S1"]["vhod"].__setitem__("gruppy", "pary"), ["S1"]),
        ("H07", lambda m: m["S2"]["vhod"].__delitem__("gruppy"), ["S2"]),
        ("H13", lambda m: m["S2"].__setitem__("napravleniya", "dlinnye"), ["S2"]),
        ("H13", lambda m: m["S1"]["trend"].update(rezhim="po_trendu", tf="1d", okno=200, naklon=False), ["S1"]),
        ("H16", lambda m: m["S1"].__setitem__("napravleniya", "obe"), ["S1"]),
        ("H16", lambda m: m["S2"]["trend"].__setitem__("rezhim", "net"), ["S2"]),
        ("H17", lambda m: m["S1"]["dop"]["cena_z"].__setitem__("porog", 2.0), ["S1"]),
        ("H17", lambda m: m["S2"].__delitem__("dop"), ["S2"]),
        ("H18", lambda m: m["S2"]["dop"]["cena_z"].__setitem__("okno", 50), ["S2"]),
        ("H20", lambda m: m["S1"]["vhod"].__setitem__("baza", "otnositelno_indeksa"), ["S1"]),
        ("H21", lambda m: m["S1"]["vyhod"].__setitem__("srednyaya", {"tip": "z", "z": 0.5}), ["S1"]),
        ("H21", lambda m: m["S2"]["vyhod"].__setitem__("srednyaya", {"tip": "peresechenie"}), ["S2"]),
        ("H24", lambda m: m["S1"]["vhod"].__setitem__("porog", 2.5), ["S1"]),
        ("H26", lambda m: m["S2"]["vhod"].__setitem__("baza", "dohodnost"), ["S2"]),
        ("H28", lambda m: m["S1"]["otbor"].__setitem__("n_sil", 3), ["S1"]),
        ("H28", lambda m: m["S2"]["otbor"].__setitem__("sila", "z"), ["S2"]),
        ("H28", lambda m: m["S1"].__delitem__("otbor"), ["S1"]),
        ("H27", lambda m: m["S1"]["otbor"].__setitem__("n_sil", 2) if "otbor" in m["S1"] else m["S1"].__setitem__("otbor", {"n_sil": 2, "sila": "z"}), ["S1"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    assert sverit("H01", zag("H02"), rows) != []                                       # карточка другого варианта
