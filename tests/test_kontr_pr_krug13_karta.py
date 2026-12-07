"""K15-13a, круг 13: 16 карточек `varianty/N01.json … N16.json` равны таблице и разделу «Общие» `KARTOCHKA_13.md`; все 16 вариантов читаются
загрузчиком движка (K24: tf_signala = 1w); список и два ключа карточки круга; толкования Р146… записаны; блоки S1 и S2 (без id, описания,
семейства, оговорки) не повторяют ни один прежний вариант кругов 1–12 с тем же `den` и `dividendy`. Ожидание строится из текста карточки
(разбор таблицы), не из JSON. Счёта нет: только `variant.zagruzit`, `variant.hesh`. Мутанты: подмена окна, порога, времени, ТФ, базы, фильтра
рынка, тренда, выхода, направлений, n_sil, семейства, den, dividendy, лишний ключ — ловятся."""
import copy
import dataclasses
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_13.md"
VAR = DOC / "varianty"
IDS = [f"N{i:02d}" for i in range(1, 17)]
OGOV = "недельный вариант: см. оговорку KARTOCHKA_13"
SVOI = ("N", "KARTOCHKA")
TREND200 = {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False}
RYNOK200 = {"rezhim": "vyshe", "tf": "1d", "okno": 200}


def tekst():
    return KARTA.read_text(encoding="utf-8")


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def tablicy():
    """{id: dict(...)} — из таблицы раздела «Варианты» карточки: окно, порог, время, фильтр, прочее, семейство."""
    razdel = tekst().split("\n## Варианты\n")[1].split("\n## Шаги")[0]
    r = {}
    for ln in razdel.split("\n"):
        if not re.match(r"^\| N\d\d \|", ln):
            continue
        c = kletki(ln)
        assert len(c) == 7 and c[0] not in r, ln
        r[c[0]] = dict(okno=int(c[1]), porog=float(c[2].replace(",", ".")), vremya=int(c[3]), rynok=c[4].startswith("рынок"),
                       trend=c[4].startswith("тренд"), net_vyhod="выход только по времени" in c[5], obe="обе стороны" in c[5],
                       nsil=3 if "n_sil = 3" in c[5] else None, sem=re.search(r"`(\w+)`", c[6])[1])
    return r


def ozhidanie(row, tip_vyhoda):
    """Набор правил (S1 или S2) по строке карточки и разделу «Общие»: 1w/1d, den = osnovnaya, длинные (кроме «обе стороны»), база cena,
    тренд — нет (кроме «тренд 200»), рынок — нет (кроме «рынок 200»), выход S1 z 0,5 / S2 peresechenie (кроме «только по времени»)."""
    if row["net_vyhod"]:
        sred = {"tip": "net"}
    else:
        sred = {"tip": "z", "z": 0.5} if tip_vyhoda == "z" else {"tip": tip_vyhoda}
    s = {"tf_signala": "1w", "tf_vhoda": "1d", "sessii": "osnovnaya", "napravleniya": "obe" if row["obe"] else "dlinnye",
         "vhod": {"okno": row["okno"], "porog": row["porog"], "razvorot": False, "baza": "cena"},
         "trend": dict(TREND200) if row["trend"] else {"rezhim": "net"},
         "vyhod": {"srednyaya": sred, "atr_okno": 14, "pauza": 0, "max_bar": row["vremya"]}, "parametry": {"rezhim": "postoyannye"}}
    if row["rynok"]:
        s["rynok"] = dict(RYNOK200)
    if row["nsil"]:
        s["otbor"] = {"n_sil": row["nsil"], "sila": "z" if tip_vyhoda == "z" else "vyhod"}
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
    if j.get("S2") != ozhidanie(row, "peresechenie"):
        bad.append("S2")
    if set(j) - {"id", "opisanie", "semejstvo", "ogovorka", "dividendy", "den", "S1", "S2"}:
        bad.append("lishnee")
    return bad


def test_tablica_16_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = tekst()
    assert "Попытки № 565–596 (16 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 565" in t
    assert "`tf_signala = 1w`" in t and "`tf_vhoda = 1d`" in t and "`den = osnovnaya`" in t
    assert "выход S1 `z` при |z| < 0,5, S2 `peresechenie`" in t and "база `cena`" in t and "тренд — нет; рынок — нет" in t
    g = lambda k: [rows[h][k] for h in IDS]
    assert g("sem") == ["1w_cena_div"] * 6 + ["1w_cena_rynok_div"] * 2 + ["1w_cena_trend_div"] * 2 + ["1w_cena_rynok_div"] * 2 \
        + ["1w_cena_vremya_div"] * 2 + ["1w_cena_obe_div", "1w_cena_nsil_div"]
    assert g("okno") == [20, 20, 20, 20, 10, 40, 20, 20, 20, 20, 20, 10, 20, 20, 20, 20]
    assert g("porog") == [2.0, 2.0, 2.0, 1.5, 2.0, 2.0, 2.0, 1.5, 2.0, 1.5, 1.5, 1.5, 2.0, 1.5, 2.0, 1.5]
    assert g("vremya") == [5, 10, 20, 10, 10, 10, 10, 10, 10, 10, 5, 5, 10, 5, 10, 10]
    assert [h for h in IDS if rows[h]["rynok"]] == ["N07", "N08", "N11", "N12", "N14", "N16"]
    assert [h for h in IDS if rows[h]["trend"]] == ["N09", "N10"]
    assert [h for h in IDS if rows[h]["net_vyhod"]] == ["N13", "N14"]
    assert [h for h in IDS if rows[h]["obe"]] == ["N15"] and [h for h in IDS if rows[h]["nsil"]] == ["N16"]


@pytest.mark.parametrize("hid", IDS)
def test_n_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True
    assert v.S1.tf_signala == v.S2.tf_signala == "1w" and v.S1.tf_vhoda == v.S2.tf_vhoda == "1d"
    assert v.S1.vhod == v.S2.vhod and v.S1.rynok == v.S2.rynok and v.S1.vhod.baza == "cena" and v.S1.ansambl is None


def test_osobye_stroki_po_tekstu_karty():
    z = lambda h: variant.zagruzit(VAR / f"{h}.json")
    assert [z(h).S1.vyhod.max_bar for h in IDS] == [5, 10, 20, 10, 10, 10, 10, 10, 10, 10, 5, 5, 10, 5, 10, 10]    # дни
    assert all(z(h).S1.trend.rezhim == "net" for h in IDS if h not in ("N09", "N10"))
    assert all(z(h).S1.trend.rezhim == "po_trendu" and z(h).S2.trend.okno == 200 and z(h).S1.trend.tf == "1d" for h in ("N09", "N10"))
    assert all("rynok" not in zag(h)["S1"] and "rynok" not in zag(h)["S2"] for h in IDS if h not in ("N07", "N08", "N11", "N12", "N14", "N16"))
    assert all(z(h).S1.rynok.rezhim == "vyshe" and z(h).S2.rynok.okno == 200 and z(h).S1.rynok.tf == "1d" for h in ("N07", "N08", "N11", "N12", "N14", "N16"))
    assert all(z(h).S1.vyhod.srednyaya.tip == z(h).S2.vyhod.srednyaya.tip == "net" for h in ("N13", "N14"))
    assert all(z(h).S1.vyhod.srednyaya.tip == "z" and z(h).S2.vyhod.srednyaya.tip == "peresechenie" for h in IDS if h not in ("N13", "N14"))
    assert z("N15").S1.napravleniya == z("N15").S2.napravleniya == "obe"
    assert all(z(h).S1.napravleniya == "dlinnye" for h in IDS if h != "N15")
    assert z("N16").S1.otbor.n_sil == z("N16").S2.otbor.n_sil == 3
    assert all(z(h).S1.otbor.n_sil is None and z(h).S2.otbor.n_sil is None for h in IDS if h != "N16")


def test_heshi_16_razlichny_i_otlichny_ot_prezhnih():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 16, sorted(h.items())
    prezhnie = [p for p in VAR.glob("*.json") if not p.stem.startswith(SVOI) and "sborka" not in json.loads(p.read_text(encoding="utf-8"))]
    chuzhie = {variant.hesh(variant.zagruzit(p)) for p in prezhnie}
    assert len(prezhnie) >= 278 and len(chuzhie) >= 278
    assert not (set(h.values()) & chuzhie)


def blok(v):
    """Правила без id, описания, семейства, оговорки: (den, dividendy, S1, S2) — нормализованно, с умолчаниями загрузчика."""
    return (v.den, v.dividendy, dataclasses.asdict(v.S1), dataclasses.asdict(v.S2))


def test_net_povtorov_prezhnih_pravil():
    prezhnie = {p.stem: blok(variant.zagruzit(p)) for p in VAR.glob("*.json") if not p.stem.startswith(SVOI) and "sborka" not in json.loads(p.read_text(encoding="utf-8"))}
    assert len(prezhnie) >= 278
    for hid in IDS:
        b = blok(variant.zagruzit(VAR / f"{hid}.json"))
        sovpali = sorted(k for k, p in prezhnie.items() if p == b)
        assert sovpali == [], (hid, sovpali)
    novye = [blok(variant.zagruzit(VAR / f"{hid}.json")) for hid in IDS]
    assert all(novye[i] != novye[j] for i in range(16) for j in range(i))
    i06 = blok(variant.zagruzit(VAR / "I06.json"))                                    # самопроверка ловушки
    assert [k for k, p in prezhnie.items() if p == i06] == ["I06"]


def test_spisok_i_klyuchi_kartochki_kruga_13():
    k = json.loads((VAR / "KARTOCHKA_13.json").read_text(encoding="utf-8"))
    assert k == {"karta": 13, "varianty": IDS, "popytka_nachalo": 565, "opredelenie": "s_dividendami", "shkala": "kalendarnaya"}
    assert len(k["varianty"]) == 16 and sorted(p.stem for p in VAR.glob("N[0-9][0-9].json")) == IDS


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_13_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(146, 146 + len(nomera))) and len(nomera) >= 10
    for tema in ("J09.json", "I06.json", "G04.json", "tf_signala = 1w", "tf_vhoda = 1d", "vhod.baza = cena", "max_bar", "в днях",
                 "srednyaya.tip = net", "napravleniya = obe", "otbor.n_sil = 3", "Семейства", "Р1–Р145", "565", "K24", "nedelya"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    cases = [
        ("N01", lambda m: m["S1"]["vhod"].__setitem__("okno", 40), ["S1"]),
        ("N03", lambda m: m["S2"]["vhod"].__setitem__("okno", 10), ["S2"]),
        ("N02", lambda m: m["S1"]["vyhod"].__setitem__("max_bar", 5), ["S1"]),
        ("N03", lambda m: m["S2"]["vyhod"].__setitem__("max_bar", 10), ["S2"]),
        ("N04", lambda m: m["S1"]["vhod"].__setitem__("porog", 2.0), ["S1"]),
        ("N08", lambda m: m["S2"]["vhod"].__setitem__("porog", 2.0), ["S2"]),
        ("N01", lambda m: m["S1"].__setitem__("tf_signala", "1d"), ["S1"]),
        ("N01", lambda m: m["S2"].__setitem__("tf_vhoda", "1w"), ["S2"]),
        ("N01", lambda m: m["S2"]["vhod"].__setitem__("baza", "otnositelno_indeksa"), ["S2"]),
        ("N01", lambda m: m["S1"]["vhod"].__setitem__("beta_okno", 250), ["S1"]),
        ("N07", lambda m: m["S1"].__delitem__("rynok"), ["S1"]),
        ("N07", lambda m: m["S2"]["rynok"].__setitem__("okno", 100), ["S2"]),
        ("N07", lambda m: m["S1"]["rynok"].__setitem__("rezhim", "nizhe"), ["S1"]),
        ("N07", lambda m: m["S1"]["rynok"].__setitem__("tf", "1w"), ["S1"]),
        ("N01", lambda m: m["S1"].__setitem__("rynok", dict(RYNOK200)), ["S1"]),
        ("N09", lambda m: m["S1"].__setitem__("trend", {"rezhim": "net"}), ["S1"]),
        ("N10", lambda m: m["S2"]["trend"].__setitem__("okno", 150), ["S2"]),
        ("N09", lambda m: m["S2"].__setitem__("rynok", dict(RYNOK200)), ["S2"]),
        ("N02", lambda m: m["S1"].__setitem__("trend", dict(TREND200)), ["S1"]),
        ("N13", lambda m: m["S1"]["vyhod"].__setitem__("srednyaya", {"tip": "z", "z": 0.5}), ["S1"]),
        ("N14", lambda m: m["S2"]["vyhod"].__setitem__("srednyaya", {"tip": "peresechenie"}), ["S2"]),
        ("N01", lambda m: m["S2"]["vyhod"].__setitem__("srednyaya", {"tip": "net"}), ["S2"]),
        ("N15", lambda m: m["S1"].__setitem__("napravleniya", "dlinnye"), ["S1"]),
        ("N01", lambda m: m["S2"].__setitem__("napravleniya", "obe"), ["S2"]),
        ("N16", lambda m: m["S1"]["otbor"].__setitem__("n_sil", 2), ["S1"]),
        ("N16", lambda m: m["S2"]["otbor"].__setitem__("sila", "z"), ["S2"]),
        ("N16", lambda m: m["S2"].__delitem__("otbor"), ["S2"]),
        ("N01", lambda m: m["S1"].__setitem__("otbor", {"n_sil": 3, "sila": "z"}), ["S1"]),
        ("N01", lambda m: m["S2"].__setitem__("dop", {"rezhim_vol_max": 1.0}), ["S2"]),
        ("N01", lambda m: m.__setitem__("den", "fajl"), ["den"]),
        ("N01", lambda m: m.__setitem__("dividendy", False), ["dividendy"]),
        ("N01", lambda m: m.__setitem__("semejstvo", "1w_cena_obe_div"), ["semejstvo"]),
        ("N01", lambda m: m.__setitem__("id", "N02"), ["id"]),
        ("N01", lambda m: m.__setitem__("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    assert sverit("N01", zag("N02"), rows) != []                                       # карточка другого варианта
