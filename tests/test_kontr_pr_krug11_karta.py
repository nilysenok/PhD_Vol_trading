"""K15-11a, круг 11: 20 карточек `varianty/L01.json … L20.json` равны таблицам и разделу «Общие» `KARTOCHKA_11.md`; все 20 вариантов читаются
загрузчиком движка; список и два ключа карточки круга; толкования Р128… записаны; блоки S1 и S2 (без id, описания, семейства, оговорки) не повторяют
ни один прежний вариант кругов 1–10 с тем же `den` и `dividendy`. Ожидание строится из текста карточки (разбор таблиц), не из JSON.
Счёта нет: только `variant.zagruzit`, `variant.hesh`. Мутанты: подмена окна, времени, базы, группировки, beta_okno, фильтра рынка, режима,
выхода, тренда, семейства, den, dividendy, лишний ключ — ловятся."""
import copy
import dataclasses
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_11.md"
VAR = DOC / "varianty"
IDS = [f"L{i:02d}" for i in range(1, 21)]
OGOV_DEN = "дневной вариант: см. оговорку KARTOCHKA_11"


def tekst():
    return KARTA.read_text(encoding="utf-8")


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def tablicy():
    """{id: dict(...)} — из таблиц раздела «Варианты» карточки (заголовок блока: база, группировка, семейство; строки: окно, время, «+ рынок»)."""
    razdel = "\n" + tekst().split("\n## Варианты\n")[1].split("\n## Шаги")[0]
    r = {}
    for blok in razdel.split("\n### ")[1:]:
        zag_, *strok = blok.split("\n")
        sem = re.search(r"семейство `(\w+)`", zag_)[1]
        bg = re.search(r"\(`(\w+)`, `(\w+)`\)", zag_)
        vmax = re.search(r"`dop\.rezhim_vol_max = ([\d.]+)`", zag_)
        for ln in strok:
            m = re.match(r"^\| (L\d\d) \|", ln)
            if not m:
                continue
            c = kletki(ln)
            if vmax:                                                          # Д: id | основа
                osnova = re.match(r"(L\d\d) \(", c[1])[1]
                row = dict(r[osnova], vmax=float(vmax[1]), sem=sem)
            else:                                                             # id | окно | время | отличие
                row = dict(baza=bg[1], gruppy=bg[2], okno=int(c[1]), vremya=int(c[2]), rynok="+ рынок" in c[3], vmax=None, sem=sem)
            assert c[0] not in r
            r[c[0]] = row
    return r


def ozhidanie(row, tip_vyhoda):
    """Набор правил (S1 или S2) по строке карточки и разделу «Общие»: 1d/1d, den = osnovnaya, длинные, порог 2,0, тренд 200, beta_okno 250."""
    vhod = {"okno": row["okno"], "porog": 2.0, "razvorot": False, "baza": row["baza"], "gruppy": row["gruppy"]}
    if row["baza"] != "otnositelno_gruppy":
        vhod["beta_okno"] = 250
    vyhod = {"srednyaya": {"tip": "z", "z": 0.5} if tip_vyhoda == "z" else {"tip": tip_vyhoda}, "atr_okno": 14, "pauza": 0, "max_bar": row["vremya"]}
    s = {"tf_signala": "1d", "tf_vhoda": "1d", "sessii": "osnovnaya", "napravleniya": "dlinnye", "vhod": vhod,
         "trend": {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False}, "vyhod": vyhod, "parametry": {"rezhim": "postoyannye"}}
    if row["rynok"]:
        s["rynok"] = {"rezhim": "vyshe", "tf": "1d", "okno": 200}
    if row["vmax"]:
        s["dop"] = {"rezhim_vol_max": row["vmax"]}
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


def test_tablica_20_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = tekst()
    assert "Попытки № 501–540 (20 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 501" in t
    assert "`den = osnovnaya`" in t and "выход S1 `z` при |z| < 0,5, S2 `peresechenie`" in t and "тренд `po_trendu`, 1d, 200" in t
    assert "порог 2,0" in t and "`beta_okno` 250" in t and "`rynok`: `vyshe`, `1d`, 200" in t
    sem = lambda a, b: {rows[f"L{i:02d}"]["sem"] for i in range(a, b + 1)}
    assert [sem(*p) for p in ((1, 6), (7, 11), (12, 14), (15, 18), (19, 20))] == [
        {"1d_beta_otrasl_div"}, {"1d_korzina_div"}, {"1d_beta_korzina_div"}, {"1d_dva_faktora_div"}, {"1d_novye_rezhim_div"}]
    g = lambda k: [rows[h][k] for h in IDS]
    assert g("okno") == [50, 50, 100, 100, 50, 100, 50, 50, 100, 50, 50, 50, 50, 50, 50, 50, 100, 50, 50, 50]
    assert g("vremya") == [5, 10, 10, 5, 5, 10, 5, 10, 10, 5, 10, 5, 10, 5, 5, 10, 10, 5, 5, 5]
    assert [h for h in IDS if rows[h]["rynok"]] == ["L05", "L06", "L10", "L11", "L14", "L18", "L19", "L20"]
    assert g("baza") == ["ostatok_beta_gruppy"] * 6 + ["otnositelno_gruppy"] * 5 + ["ostatok_beta_gruppy"] * 3 + ["ostatok_dva"] * 4 \
        + ["otnositelno_gruppy", "ostatok_beta_gruppy"]
    assert g("gruppy") == ["otrasli"] * 6 + ["vse"] * 8 + ["otrasli"] * 4 + ["vse", "otrasli"]
    assert [h for h in IDS if rows[h]["vmax"]] == ["L19", "L20"]


@pytest.mark.parametrize("hid", IDS)
def test_l_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True
    assert v.S1.tf_signala == v.S1.tf_vhoda == v.S2.tf_signala == v.S2.tf_vhoda == "1d"
    assert v.S1.vhod == v.S2.vhod and v.S1.rynok == v.S2.rynok and v.S1.dop == v.S2.dop and v.S1.ansambl is None and v.S1.otbor.n_sil is None and v.S2.otbor.n_sil is None


def test_osobye_stroki_po_tekstu_karty():
    z = lambda h: variant.zagruzit(VAR / f"{h}.json")
    assert [(z(h).S1.vhod.baza, z(h).S1.vhod.gruppy, z(h).S2.vhod.beta_okno) for h in ("L01", "L07", "L12", "L15")] == [
        ("ostatok_beta_gruppy", "otrasli", 250), ("otnositelno_gruppy", "vse", 250), ("ostatok_beta_gruppy", "vse", 250), ("ostatok_dva", "otrasli", 250)]
    assert all(z(h).S1.rynok.rezhim == "vyshe" and z(h).S2.rynok.okno == 200 for h in ("L05", "L06", "L10", "L11", "L14", "L18", "L19", "L20"))
    assert all(z(h).S1.rynok.rezhim == "net" for h in ("L01", "L07", "L12", "L15"))
    assert (z("L19").S1.dop.rezhim_vol_max, z("L20").S2.dop.rezhim_vol_max, z("L19").S1.dop.rezhim_vol_min) == (1.0, 1.0, None)
    assert all(z(h).S1.dop is None or z(h).S1.dop.rezhim_vol_max is None for h in IDS if h not in ("L19", "L20"))
    assert all(z(h).S1.vyhod.srednyaya.tip == "z" and z(h).S2.vyhod.srednyaya.tip == "peresechenie" for h in IDS)
    assert all(z(h).S1.trend.rezhim == "po_trendu" and z(h).S1.trend.okno == 200 for h in IDS)


def test_heshi_20_razlichny_i_otlichny_ot_prezhnih():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 20, sorted(h.items())
    prezhnie = [p for p in VAR.glob("*.json") if not p.stem.startswith(("L", "KARTOCHKA")) and "sborka" not in json.loads(p.read_text(encoding="utf-8"))]
    chuzhie = {variant.hesh(variant.zagruzit(p)) for p in prezhnie}
    assert len(prezhnie) >= 240 and len(chuzhie) >= 240
    assert not (set(h.values()) & chuzhie)


def blok(v):
    """Правила без id, описания, семейства, оговорки: (den, dividendy, S1, S2) — нормализованно, с умолчаниями загрузчика."""
    return (v.den, v.dividendy, dataclasses.asdict(v.S1), dataclasses.asdict(v.S2))


def test_net_povtorov_prezhnih_pravil():
    prezhnie = {p.stem: blok(variant.zagruzit(p)) for p in VAR.glob("*.json") if not p.stem.startswith(("L", "KARTOCHKA")) and "sborka" not in json.loads(p.read_text(encoding="utf-8"))}
    assert len(prezhnie) >= 240
    for hid in IDS:
        b = blok(variant.zagruzit(VAR / f"{hid}.json"))
        sovpali = sorted(k for k, p in prezhnie.items() if p == b)
        assert sovpali == [], (hid, sovpali)
    novye = [blok(variant.zagruzit(VAR / f"{hid}.json")) for hid in IDS]
    assert all(novye[i] != novye[j] for i in range(20) for j in range(i))
    # самопроверка ловушки: прежний вариант (I06) находит сам себя
    i06 = blok(variant.zagruzit(VAR / "I06.json"))
    assert [k for k, p in prezhnie.items() if p == i06] == ["I06"]


def test_spisok_i_klyuchi_kartochki_kruga_11():
    k = json.loads((VAR / "KARTOCHKA_11.json").read_text(encoding="utf-8"))
    assert k == {"karta": 11, "varianty": IDS, "popytka_nachalo": 501, "opredelenie": "s_dividendami", "shkala": "kalendarnaya"}
    assert len(k["varianty"]) == 20 and sorted(p.stem for p in VAR.glob("L[0-9][0-9].json")) == IDS


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_11_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(128, 128 + len(nomera))) and len(nomera) >= 8
    for tema in ("H01.json", "H07.json", "I06.json", "J22.json", "beta_okno", "ostatok_beta_gruppy", "ostatok_dva", "vse", "rezhim_vol_max",
                 "L10", "L05", "Семейства", "Р1–Р127", "501"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    cases = [
        ("L01", lambda m: m["S1"]["vhod"].__setitem__("okno", 100), ["S1"]),
        ("L03", lambda m: m["S2"]["vhod"].__setitem__("okno", 50), ["S2"]),
        ("L02", lambda m: m["S1"]["vyhod"].__setitem__("max_bar", 5), ["S1"]),
        ("L04", lambda m: m["S2"]["vyhod"].__setitem__("max_bar", 10), ["S2"]),
        ("L01", lambda m: m["S1"]["vhod"].__setitem__("porog", 1.5), ["S1"]),
        ("L01", lambda m: m["S2"]["vhod"].__setitem__("baza", "ostatok_beta"), ["S2"]),
        ("L01", lambda m: m["S1"]["vhod"].__setitem__("gruppy", "vse"), ["S1"]),
        ("L01", lambda m: m["S2"]["vhod"].__setitem__("beta_okno", 125), ["S2"]),
        ("L01", lambda m: m["S1"]["vhod"].__delitem__("beta_okno"), ["S1"]),
        ("L07", lambda m: m["S1"]["vhod"].__setitem__("beta_okno", 250), ["S1"]),
        ("L07", lambda m: m["S2"]["vhod"].__setitem__("gruppy", "otrasli"), ["S2"]),
        ("L12", lambda m: m["S2"]["vhod"].__setitem__("gruppy", "otrasli"), ["S2"]),
        ("L15", lambda m: m["S1"]["vhod"].__setitem__("baza", "ostatok_beta_gruppy"), ["S1"]),
        ("L05", lambda m: m["S1"].__delitem__("rynok"), ["S1"]),
        ("L06", lambda m: m["S2"]["rynok"].__setitem__("okno", 300), ["S2"]),
        ("L18", lambda m: m["S1"]["rynok"].__setitem__("rezhim", "nizhe"), ["S1"]),
        ("L01", lambda m: m["S2"].__setitem__("rynok", {"rezhim": "vyshe", "tf": "1d", "okno": 200}), ["S2"]),
        ("L19", lambda m: m["S1"]["dop"].__setitem__("rezhim_vol_max", 1.2), ["S1"]),
        ("L19", lambda m: m["S2"].__setitem__("dop", {"rezhim_vol_min": 1.0}), ["S2"]),
        ("L20", lambda m: m["S2"].__delitem__("dop"), ["S2"]),
        ("L20", lambda m: m["S1"]["vhod"].__setitem__("gruppy", "vse"), ["S1"]),
        ("L10", lambda m: m["S1"].__setitem__("dop", {"rezhim_vol_max": 1.0}), ["S1"]),
        ("L01", lambda m: m["S1"]["trend"].__setitem__("okno", 150), ["S1"]),
        ("L01", lambda m: m["S2"]["trend"].__setitem__("rezhim", "net"), ["S2"]),
        ("L01", lambda m: m["S2"].__setitem__("napravleniya", "obe"), ["S2"]),
        ("L01", lambda m: m["S1"]["vyhod"].__setitem__("srednyaya", {"tip": "net"}), ["S1"]),
        ("L01", lambda m: m["S2"]["vyhod"].__setitem__("srednyaya", {"tip": "z", "z": 0.5}), ["S2"]),
        ("L01", lambda m: m.__setitem__("den", "fajl"), ["den"]),
        ("L01", lambda m: m.__setitem__("dividendy", False), ["dividendy"]),
        ("L01", lambda m: m.__setitem__("semejstvo", "1d_korzina_div"), ["semejstvo"]),
        ("L01", lambda m: m.__setitem__("id", "L02"), ["id"]),
        ("L01", lambda m: m.__setitem__("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    assert sverit("L01", zag("L02"), rows) != []                                       # карточка другого варианта
