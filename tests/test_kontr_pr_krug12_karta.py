"""K15-12a, круг 12: 12 карточек `varianty/M01.json … M12.json` равны таблице и разделу «Общие» `KARTOCHKA_12.md`; все 12 вариантов читаются
загрузчиком движка; список и два ключа карточки круга; толкования Р137… записаны; блоки S1 и S2 (без id, описания, семейства, оговорки) не повторяют
ни один прежний вариант кругов 1–11 с тем же `den` и `dividendy`. Ожидание строится из текста карточки (разбор таблицы), не из JSON.
Счёта нет: только `variant.zagruzit`, `variant.hesh`. Мутанты: подмена окна, порога, времени, базы, группировки, beta_okno, фильтра рынка,
тренда, выхода, семейства, den, dividendy, лишний ключ — ловятся."""
import copy
import dataclasses
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_12.md"
VAR = DOC / "varianty"
IDS = [f"M{i:02d}" for i in range(1, 13)]
OGOV_DEN = "дневной вариант: см. оговорку KARTOCHKA_12"
SVOI = ("M", "KARTOCHKA")


def tekst():
    return KARTA.read_text(encoding="utf-8")


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def tablicy():
    """{id: dict(...)} — из таблицы раздела «Варианты» карточки: база, группировка, «с трендом», окно, порог, время, семейство."""
    razdel = tekst().split("\n## Варианты\n")[1].split("\n## Шаги")[0]
    r = {}
    for ln in razdel.split("\n"):
        if not re.match(r"^\| M\d\d \|", ln):
            continue
        c = kletki(ln)
        toks = re.findall(r"`(\w+)`", c[1])
        assert c[0] not in r
        r[c[0]] = dict(baza=toks[0], gruppy=toks[1] if len(toks) > 1 else None, trend="с трендом 200" in c[1],
                       okno=int(c[2]), porog=float(c[3].replace(",", ".")), vremya=int(c[4]), sem=re.search(r"`(\w+)`", c[5])[1])
    return r


def ozhidanie(row, tip_vyhoda):
    """Набор правил (S1 или S2) по строке карточки и разделу «Общие»: 1d/1d, den = osnovnaya, длинные, тренд — нет (кроме «с трендом 200»),
    фильтр рынка vyshe 1d 200 (кроме «без фильтра рынка»), beta_okno 250 у остатков."""
    vhod = {"okno": row["okno"], "porog": row["porog"], "razvorot": False, "baza": row["baza"]}
    if row["gruppy"]:
        vhod["gruppy"] = row["gruppy"]
    if row["baza"] != "otnositelno_gruppy":
        vhod["beta_okno"] = 250
    vyhod = {"srednyaya": {"tip": "z", "z": 0.5} if tip_vyhoda == "z" else {"tip": tip_vyhoda}, "atr_okno": 14, "pauza": 0, "max_bar": row["vremya"]}
    trend = {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False} if row["trend"] else {"rezhim": "net"}
    s = {"tf_signala": "1d", "tf_vhoda": "1d", "sessii": "osnovnaya", "napravleniya": "dlinnye", "vhod": vhod,
         "trend": trend, "vyhod": vyhod, "parametry": {"rezhim": "postoyannye"}}
    if not row["trend"]:
        s["rynok"] = {"rezhim": "vyshe", "tf": "1d", "okno": 200}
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
    if j.get("S1") != ozhidanie(row, "z"):
        bad.append("S1")
    if j.get("S2") != ozhidanie(row, "peresechenie"):
        bad.append("S2")
    if set(j) - {"id", "opisanie", "semejstvo", "ogovorka", "dividendy", "den", "S1", "S2"}:
        bad.append("lishnee")
    return bad


def test_tablica_12_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = tekst()
    assert "Попытки № 541–564 (12 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 541" in t
    assert "`den = osnovnaya`" in t and "выход S1 `z` при |z| < 0,5, S2 `peresechenie`" in t and "**тренд — нет (`trend.rezhim = net`)**" in t
    assert "порог 2,0" in t and "`beta_okno` 250" in t and "`rynok`: `vyshe`, `1d`, 200" in t
    g = lambda k: [rows[h][k] for h in IDS]
    assert g("sem") == ["1d_beta_otrasl_rynok_div"] * 4 + ["1d_dva_faktora_rynok_div"] * 2 + ["1d_beta_rynok_bez_trenda_div"] * 2 \
        + ["1d_otrasl_rynok_bez_trenda_div"] * 2 + ["1d_korzina_rynok_bez_trenda_div", "1d_korzina_div"]
    assert g("okno") == [50, 50, 100, 100, 50, 100, 50, 100, 100, 100, 50, 50]
    assert g("porog") == [2.0, 2.0, 2.0, 2.5, 2.0, 2.0, 2.0, 2.0, 2.0, 2.5, 2.5, 2.5]
    assert g("vremya") == [5, 10, 10, 10, 5, 10, 5, 10, 10, 10, 5, 5]
    assert g("baza") == ["ostatok_beta_gruppy"] * 4 + ["ostatok_dva"] * 2 + ["ostatok_beta"] * 2 + ["otnositelno_gruppy"] * 4
    assert g("gruppy") == ["otrasli"] * 6 + [None] * 2 + ["otrasli"] * 2 + ["vse"] * 2
    assert [h for h in IDS if rows[h]["trend"]] == ["M12"]


@pytest.mark.parametrize("hid", IDS)
def test_m_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True
    assert v.S1.tf_signala == v.S1.tf_vhoda == v.S2.tf_signala == v.S2.tf_vhoda == "1d"
    assert v.S1.vhod == v.S2.vhod and v.S1.rynok == v.S2.rynok and v.S1.dop == v.S2.dop and v.S1.ansambl is None and v.S1.otbor.n_sil is None and v.S2.otbor.n_sil is None


def test_osobye_stroki_po_tekstu_karty():
    z = lambda h: variant.zagruzit(VAR / f"{h}.json")
    assert [(z(h).S1.vhod.baza, z(h).S1.vhod.gruppy, z(h).S2.vhod.beta_okno) for h in ("M01", "M05", "M07", "M09")] == [
        ("ostatok_beta_gruppy", "otrasli", 250), ("ostatok_dva", "otrasli", 250), ("ostatok_beta", z("M07").S1.vhod.gruppy, 250), ("otnositelno_gruppy", "otrasli", z("M09").S2.vhod.beta_okno)]
    assert [z(h).S1.vhod.baza for h in ("M11", "M12")] == ["otnositelno_gruppy"] * 2 and {z(h).S2.vhod.gruppy for h in ("M11", "M12")} == {"vse"}
    # тренд — нет у M01–M11 (как у J09); M12 — тренд 200 и без фильтра рынка
    assert all(z(h).S1.trend.rezhim == "net" and z(h).S2.trend.rezhim == "net" for h in IDS[:11])
    assert z("M12").S1.trend.rezhim == "po_trendu" and z("M12").S1.trend.okno == 200 and z("M12").S2.trend.okno == 200
    assert all(z(h).S1.rynok.rezhim == "vyshe" and z(h).S2.rynok.okno == 200 for h in IDS[:11])
    assert z("M12").S1.rynok.rezhim == "net" and z("M12").S2.rynok.rezhim == "net"
    assert "rynok" not in zag("M12")["S1"] and "rynok" not in zag("M12")["S2"]
    assert all(z(h).S1.dop is None or z(h).S1.dop.rezhim_vol_max is None for h in IDS)
    assert all(z(h).S1.vyhod.srednyaya.tip == "z" and z(h).S2.vyhod.srednyaya.tip == "peresechenie" for h in IDS)
    assert [z(h).S1.vhod.porog for h in IDS] == [2.0, 2.0, 2.0, 2.5, 2.0, 2.0, 2.0, 2.0, 2.0, 2.5, 2.5, 2.5]


def test_heshi_12_razlichny_i_otlichny_ot_prezhnih():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 12, sorted(h.items())
    prezhnie = [p for p in VAR.glob("*.json") if not p.stem.startswith(SVOI) and "sborka" not in json.loads(p.read_text(encoding="utf-8"))]
    chuzhie = {variant.hesh(variant.zagruzit(p)) for p in prezhnie}
    assert len(prezhnie) >= 260 and len(chuzhie) >= 260
    assert not (set(h.values()) & chuzhie)


def blok(v):
    """Правила без id, описания, семейства, оговорки: (den, dividendy, S1, S2) — нормализованно, с умолчаниями загрузчика."""
    return (v.den, v.dividendy, dataclasses.asdict(v.S1), dataclasses.asdict(v.S2))


def test_net_povtorov_prezhnih_pravil():
    prezhnie = {p.stem: blok(variant.zagruzit(p)) for p in VAR.glob("*.json") if not p.stem.startswith(SVOI) and "sborka" not in json.loads(p.read_text(encoding="utf-8"))}
    assert len(prezhnie) >= 260
    for hid in IDS:
        b = blok(variant.zagruzit(VAR / f"{hid}.json"))
        sovpali = sorted(k for k, p in prezhnie.items() if p == b)
        assert sovpali == [], (hid, sovpali)
    novye = [blok(variant.zagruzit(VAR / f"{hid}.json")) for hid in IDS]
    assert all(novye[i] != novye[j] for i in range(12) for j in range(i))
    # самопроверка ловушки: прежний вариант (I06) находит сам себя
    i06 = blok(variant.zagruzit(VAR / "I06.json"))
    assert [k for k, p in prezhnie.items() if p == i06] == ["I06"]


def test_spisok_i_klyuchi_kartochki_kruga_12():
    k = json.loads((VAR / "KARTOCHKA_12.json").read_text(encoding="utf-8"))
    assert k == {"karta": 12, "varianty": IDS, "popytka_nachalo": 541, "opredelenie": "s_dividendami", "shkala": "kalendarnaya"}
    assert len(k["varianty"]) == 12 and sorted(p.stem for p in VAR.glob("M[0-9][0-9].json")) == IDS


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_12_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(137, 137 + len(nomera))) and len(nomera) >= 8
    for tema in ("J09.json", "I06.json", "L01.json", "L15.json", "H01.json", "H10.json", "L07.json", "trend = {\"rezhim\": \"net\"}",
                 "M12", "rynok", "beta_okno", "Семейства", "Р1–Р136", "541"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    cases = [
        ("M01", lambda m: m["S1"]["vhod"].__setitem__("okno", 100), ["S1"]),
        ("M03", lambda m: m["S2"]["vhod"].__setitem__("okno", 50), ["S2"]),
        ("M02", lambda m: m["S1"]["vyhod"].__setitem__("max_bar", 5), ["S1"]),
        ("M04", lambda m: m["S2"]["vyhod"].__setitem__("max_bar", 5), ["S2"]),
        ("M04", lambda m: m["S1"]["vhod"].__setitem__("porog", 2.0), ["S1"]),
        ("M10", lambda m: m["S2"]["vhod"].__setitem__("porog", 2.0), ["S2"]),
        ("M01", lambda m: m["S2"]["vhod"].__setitem__("baza", "ostatok_beta"), ["S2"]),
        ("M01", lambda m: m["S1"]["vhod"].__setitem__("gruppy", "vse"), ["S1"]),
        ("M01", lambda m: m["S2"]["vhod"].__setitem__("beta_okno", 125), ["S2"]),
        ("M01", lambda m: m["S1"]["vhod"].__delitem__("beta_okno"), ["S1"]),
        ("M07", lambda m: m["S1"]["vhod"].__setitem__("gruppy", "otrasli"), ["S1"]),
        ("M07", lambda m: m["S2"]["vhod"].__delitem__("beta_okno"), ["S2"]),
        ("M09", lambda m: m["S1"]["vhod"].__setitem__("beta_okno", 250), ["S1"]),
        ("M11", lambda m: m["S2"]["vhod"].__setitem__("gruppy", "otrasli"), ["S2"]),
        ("M05", lambda m: m["S1"]["vhod"].__setitem__("baza", "ostatok_beta_gruppy"), ["S1"]),
        ("M01", lambda m: m["S1"].__delitem__("rynok"), ["S1"]),
        ("M06", lambda m: m["S2"]["rynok"].__setitem__("okno", 300), ["S2"]),
        ("M08", lambda m: m["S1"]["rynok"].__setitem__("rezhim", "nizhe"), ["S1"]),
        ("M01", lambda m: m["S1"].__setitem__("trend", {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False}), ["S1"]),
        ("M11", lambda m: m["S2"]["trend"].__setitem__("okno", 200), ["S2"]),
        ("M12", lambda m: m["S1"].__setitem__("rynok", {"rezhim": "vyshe", "tf": "1d", "okno": 200}), ["S1"]),
        ("M12", lambda m: m["S2"].__setitem__("trend", {"rezhim": "net"}), ["S2"]),
        ("M12", lambda m: m["S2"]["trend"].__setitem__("okno", 150), ["S2"]),
        ("M01", lambda m: m["S2"].__setitem__("dop", {"rezhim_vol_max": 1.0}), ["S2"]),
        ("M01", lambda m: m["S2"].__setitem__("napravleniya", "obe"), ["S2"]),
        ("M01", lambda m: m["S1"]["vyhod"].__setitem__("srednyaya", {"tip": "net"}), ["S1"]),
        ("M01", lambda m: m["S2"]["vyhod"].__setitem__("srednyaya", {"tip": "z", "z": 0.5}), ["S2"]),
        ("M01", lambda m: m.__setitem__("den", "fajl"), ["den"]),
        ("M01", lambda m: m.__setitem__("dividendy", False), ["dividendy"]),
        ("M01", lambda m: m.__setitem__("semejstvo", "1d_korzina_div"), ["semejstvo"]),
        ("M01", lambda m: m.__setitem__("id", "M02"), ["id"]),
        ("M01", lambda m: m.__setitem__("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    assert sverit("M01", zag("M02"), rows) != []                                       # карточка другого варианта
