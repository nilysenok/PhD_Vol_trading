"""K15-23a, круг 23: 12 карточек `varianty/AA01.json … AA12.json` равны таблицам и разделам «Общее» `KARTOCHKA_23.md`; все 12 читаются
загрузчиком движка (K36: `razryv_otkr.maks/stop`, `dop.ibs`, `dop.shirota`); AA08, AA11, AA12 совпадают с `I06.json` поле в поле (vhod, trend,
rynok, vyhod, napravleniya) плюс фильтр; список и три ключа карточки круга; толкования Р261… записаны; вариант целиком (пара S1+S2, без id,
описания, семейства, оговорки) не повторяет ни один прежний вариант.
Ожидание строится из текста карточки (разбор трёх таблиц) и файла I06, не из JSON кругов. Счёта нет: только `variant.zagruzit`, `variant.hesh`.
Мутанты: подмена sila, окна, порога, maks, stop, cel, vyhod_vremya, направлений, тренда, рынка, dop.ibs, dop.shirota (границы, окно, порог),
выхода-средней, max_bar, vhod, ТФ, сессии, семейства, den, dividendy, лишний ключ — ловятся."""
import copy
import dataclasses
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_23.md"
VAR = DOC / "varianty"
IDS = [f"AA{i:02d}" for i in range(1, 13)]
SEM = {"risk": "razryv_otkr_risk", "ibs": "ibs", "shir": "shirota"}
OGOV = {"risk": "вариант разрыва на открытии с ограничением риска: см. оговорку KARTOCHKA_23",
        "ibs": "дневной вариант положения закрытия в диапазоне дня: см. оговорку KARTOCHKA_23",
        "shir": "дневной вариант широты рынка: см. оговорку KARTOCHKA_23"}
TREND200 = {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False}


def tekst():
    return KARTA.read_text(encoding="utf-8")


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", "."))


def nul(s):
    return None if s == "нет" else chislo(s)


def tablicy():
    """{id: dict(sem=..., ...)} — из трёх таблиц карточки (разрыв: 3 колонки, ibs: 6, shirota: 5)."""
    t = tekst()
    razdel = t.split("\n### Разрыв на открытии с ограничением риска")[1].split("\n## Шаги")[0]
    r = {}
    for ln in razdel.split("\n"):
        if not re.match(r"^\| AA\d\d \|", ln):
            continue
        c = kletki(ln)
        assert c[0] not in r, ln
        if len(c) == 3:                                                       # id, maks S1 / S2, stop
            m = [None, None] if c[1] == "нет" else [chislo(x) for x in c[1].split("/")]
            r[c[0]] = dict(sem="risk", maks=m, stop=nul(c[2]))
        elif len(c) == 6:                                                     # id, база, vhod.porog, ibs.porog, max_bar, тренд / рынок
            r[c[0]] = dict(sem="ibs", i06=c[1].startswith("как I06"), porog=chislo(c[2]), ibs=chislo(c[3]), max_bar=int(c[4]),
                           trend=c[5].split("/")[0].strip(), rynok=c[5].split("/")[1].strip())
        else:                                                                 # id, база, dolya_min, dolya_max, тренд / рынок
            assert len(c) == 5, ln
            r[c[0]] = dict(sem="shir", i06=c[1].startswith("как I06"), dmin=nul(c[2]), dmax=nul(c[3]),
                           trend=c[4].split("/")[0].strip(), rynok=c[4].split("/")[1].strip())
    return r


def zag(hid, papka=VAR):
    return json.loads((papka / f"{hid}.json").read_text(encoding="utf-8"))


def razryv(s1, row):
    m = row["maks"][0 if s1 else 1]
    return {"tf_signala": "10m", "tf_vhoda": "10m", "sessii": "osnovnaya", "napravleniya": "obe",
            "razryv_otkr": {"sila": "z" if s1 else "polosa_razryva", "okno": 20 if s1 else 60, "porog": 2.0 if s1 else 4.0, "maks": m,
                            "stop": row["stop"], "cel": 0.5, "vyhod_vremya": None},
            "trend": {"rezhim": "net"}, "vyhod": {"srednyaya": {"tip": "net"}, "atr_okno": 14, "pauza": 0},
            "parametry": {"rezhim": "postoyannye"}}


def dnevnoy(sid, row, vhod, trend, rynok, vyhod, dop):
    r = {"tf_signala": "1d", "tf_vhoda": "1d", "sessii": "osnovnaya", "napravleniya": "dlinnye", "vhod": vhod, "trend": trend}
    if rynok is not None:
        r["rynok"] = rynok
    r.update({"dop": dop, "vyhod": vyhod, "parametry": {"rezhim": "postoyannye"}})
    return r


def ozhidanie(row, sid):
    """Набор правил S1 или S2 по строке таблицы карточки, общим условиям раздела и (AA08, AA11, AA12) файлу I06."""
    s1 = sid == "S1"
    if row["sem"] == "risk":
        return razryv(s1, row)
    dop = {"ibs": {"porog": row["ibs"]}} if row["sem"] == "ibs" else {
        "shirota": {"okno": 20, "porog": 2.0, "dolya_min": row["dmin"], "dolya_max": row["dmax"]}}
    srednyaya = {"tip": "z", "z": 0.5} if s1 else {"tip": "peresechenie"}
    if row["i06"]:                                                            # поля I06 — из его файла, не из таблицы
        i = zag("I06")[sid]
        assert row["trend"].startswith("по тренду") and row["rynok"].startswith("выше")
        r = {k: copy.deepcopy(i[k]) for k in ("tf_signala", "tf_vhoda", "sessii", "napravleniya", "vhod", "trend", "rynok", "vyhod")}
        r.update({"dop": dop, "parametry": {"rezhim": "postoyannye"}})
        return r
    vhod = {"okno": 20, "porog": row["porog"] if row["sem"] == "ibs" else 2.0, "razvorot": False, "baza": "cena"}
    trend = TREND200 if row["trend"].startswith("по тренду") else {"rezhim": "net"}
    assert row["rynok"] == "нет"
    max_bar = row["max_bar"] if row["sem"] == "ibs" else 5
    return dnevnoy(sid, row, vhod, trend, None,
                   {"srednyaya": srednyaya, "atr_okno": 14, "pauza": 0, "max_bar": max_bar}, dop)


def sverit(hid, j, rows):
    """Список расхождений карточки j (dict) с ожиданием из таблицы карточки. Пусто — равна."""
    row, bad = rows[hid], []
    if j.get("id") != hid:
        bad.append("id")
    if j.get("semejstvo") != SEM[row["sem"]]:
        bad.append("semejstvo")
    if j.get("ogovorka") != OGOV[row["sem"]]:
        bad.append("ogovorka")
    op = j.get("opisanie", "")
    if hid not in op or "`den = osnovnaya`" not in op or SEM[row["sem"]] not in op or (row.get("i06") and "I06" not in op):
        bad.append("opisanie")
    if j.get("den") != "osnovnaya":
        bad.append("den")
    if j.get("dividendy") is not True:
        bad.append("dividendy")
    for sid in ("S1", "S2"):
        if j.get(sid) != ozhidanie(row, sid):
            bad.append(sid)
    if set(j) - {"id", "opisanie", "semejstvo", "ogovorka", "dividendy", "den", "S1", "S2"}:
        bad.append("lishnee")
    return bad


def pozdnie_varianty():
    """Варианты кругов после 23-го — по спискам KARTOCHKA_N.json с N > 23 (новый круг тест не роняет)."""
    return {h for f in VAR.glob("KARTOCHKA_*.json") if int(f.stem.split("_")[1]) > 23
            for h in json.loads(f.read_text(encoding="utf-8"))["varianty"]}


def prezhnie_json():
    pozdnie = pozdnie_varianty()
    return [p for p in VAR.glob("*.json") if not p.stem.startswith("KARTOCHKA") and p.stem not in IDS and p.stem not in pozdnie
            and "sborka" not in json.loads(p.read_text(encoding="utf-8"))]


def test_tablicy_12_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = tekst()
    assert "Попытки № 801–824 (12 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 801" in t and '"bez_luchshih_dnej": 3' in t
    g = lambda k: [rows[h].get(k) for h in IDS]
    assert g("sem") == ["risk"] * 4 + ["ibs"] * 4 + ["shir"] * 4
    assert g("maks")[:4] == [[6.0, 10.0], [None, None], [6.0, 10.0], [None, None]] and g("stop")[:4] == [None, 1.0, 1.0, 0.5]
    assert g("porog")[4:8] == [1.0, 1.5, 1.0, 2.0] and g("ibs")[4:8] == [0.1, 0.2, 0.1, 0.3] and g("max_bar")[4:8] == [3, 5, 3, 5]
    assert g("i06") == [None] * 4 + [False, False, False, True] + [False, False, True, True]
    assert g("dmin")[8:] == [None, 0.5, None, 0.3] and g("dmax")[8:] == [0.12, None, 0.12, None]
    assert [rows[h]["trend"].startswith("по тренду") for h in IDS[4:]] == [False, False, True, True, False, False, True, True]
    assert [rows[h]["rynok"].startswith("выше") for h in IDS[4:]] == [False] * 3 + [True, False, False, True, True]


@pytest.mark.parametrize("hid", IDS)
def test_aa_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", ["AA08", "AA11", "AA12"])
def test_na_baze_i06_pole_v_pole(hid):
    j, i = zag(hid), zag("I06")
    for sid in ("S1", "S2"):
        for k in ("tf_signala", "tf_vhoda", "sessii", "napravleniya", "vhod", "trend", "rynok", "vyhod", "parametry"):
            assert j[sid][k] == i[sid][k], (hid, sid, k)
        assert set(j[sid]) == set(i[sid]) | {"dop"}
    assert j["S1"]["dop"] == j["S2"]["dop"]


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True and v.S1.sessii == v.S2.sessii == "osnovnaya"
    i = IDS.index(hid)
    tf = "10m" if i < 4 else "1d"
    assert v.S1.tf_signala == v.S2.tf_signala == v.S1.tf_vhoda == v.S2.tf_vhoda == tf
    if i < 4:
        assert (v.S1.razryv_otkr.sila, v.S2.razryv_otkr.sila) == ("z", "polosa_razryva")
    elif i < 8:
        assert v.S1.dop.ibs.porog == v.S2.dop.ibs.porog and v.S1.dop.shirota is None and v.S1.razryv_otkr is None
    else:
        assert v.S1.dop.shirota.okno == v.S2.dop.shirota.okno == 20 and v.S1.dop.ibs is None and v.S1.razryv_otkr is None


def test_osobye_stroki_po_tekstu_karty():
    z = lambda h: variant.zagruzit(VAR / f"{h}.json")
    for h in IDS[:4]:
        a, b = z(h).S1.razryv_otkr, z(h).S2.razryv_otkr
        assert (a.okno, b.okno, a.porog, b.porog) == (20, 60, 2.0, 4.0) and a.cel == b.cel == 0.5, h
        assert a.vyhod_vremya is None and b.vyhod_vremya is None and a.stop == b.stop, h
        assert z(h).S1.napravleniya == z(h).S2.napravleniya == "obe"
    assert (z("AA01").S1.razryv_otkr.maks, z("AA01").S2.razryv_otkr.maks, z("AA01").S1.razryv_otkr.stop) == (6.0, 10.0, None)
    assert (z("AA02").S1.razryv_otkr.maks, z("AA02").S1.razryv_otkr.stop) == (None, 1.0)
    assert (z("AA03").S2.razryv_otkr.maks, z("AA03").S2.razryv_otkr.stop) == (10.0, 1.0)
    assert (z("AA04").S2.razryv_otkr.maks, z("AA04").S2.razryv_otkr.stop) == (None, 0.5)
    for h in IDS[4:8]:
        a, b = z(h).S1, z(h).S2
        assert a.vhod.okno == b.vhod.okno and a.vhod.porog == b.vhod.porog and a.dop.ibs.porog == b.dop.ibs.porog, h
        assert a.vyhod.srednyaya.tip == "z" and a.vyhod.srednyaya.z == 0.5 and b.vyhod.srednyaya.tip == "peresechenie", h
        assert a.vyhod.max_bar == b.vyhod.max_bar and a.vyhod.pauza == b.vyhod.pauza == 0 and a.napravleniya == "dlinnye", h
    assert z("AA05").S1.dop.ibs.porog == 0.1 and z("AA06").S1.vhod.porog == 1.5 and z("AA07").S1.trend.rezhim == "po_trendu"
    assert z("AA06").S1.trend.rezhim == "net" and z("AA08").S1.rynok.rezhim == "vyshe"
    for h in IDS[8:]:
        a, b = z(h).S1.dop.shirota, z(h).S2.dop.shirota
        assert a == b and (a.okno, a.porog) == (20, 2.0), h
    assert [z(h).S1.dop.shirota.dolya_min for h in IDS[8:]] == [None, 0.5, None, 0.3]
    assert [z(h).S1.dop.shirota.dolya_max for h in IDS[8:]] == [0.12, None, 0.12, None]
    for h in IDS[8:10]:
        a, b = z(h).S1, z(h).S2
        assert a.vhod.baza == b.vhod.baza == "cena" and a.vhod.okno == 20 and a.vhod.porog == 2.0 and a.vyhod.max_bar == 5, h
        assert a.trend.rezhim == b.trend.rezhim == "net" and a.rynok.rezhim == b.rynok.rezhim == "net", h


def test_heshi_12_razlichny_i_otlichny_ot_prezhnih():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 12, sorted(h.items())
    prezhnie = prezhnie_json()
    chuzhie = {variant.hesh(variant.zagruzit(p)) for p in prezhnie}
    assert len(prezhnie) >= 380 and len(chuzhie) >= 380
    assert not (set(h.values()) & chuzhie)


def blok(v):
    """Правила без id, описания, семейства, оговорки: (den, dividendy, S1, S2) — нормализованно, с умолчаниями загрузчика."""
    return (v.den, v.dividendy, dataclasses.asdict(v.S1), dataclasses.asdict(v.S2))


def test_net_povtorov_prezhnih_pravil_celikom():
    prezhnie = {p.stem: blok(variant.zagruzit(p)) for p in prezhnie_json()}
    assert len(prezhnie) >= 380
    for hid in IDS:
        b = blok(variant.zagruzit(VAR / f"{hid}.json"))
        sovpali = sorted(k for k, p in prezhnie.items() if p == b)
        assert sovpali == [], (hid, sovpali)
    novye = [blok(variant.zagruzit(VAR / f"{hid}.json")) for hid in IDS]
    assert all(novye[i] != novye[j] for i in range(12) for j in range(i))
    assert all(n[2] != n[3] for n in novye)
    q14 = blok(variant.zagruzit(VAR / "Q14.json"))                                    # самопроверка ловушки
    assert [k for k, p in prezhnie.items() if p == q14] == ["Q14"]


def test_spisok_i_klyuchi_kartochki_kruga_23():
    k = json.loads((VAR / "KARTOCHKA_23.json").read_text(encoding="utf-8"))
    assert k == {"karta": 23, "varianty": IDS, "popytka_nachalo": 801, "opredelenie": "s_dividendami", "shkala": "kalendarnaya",
                 "bez_luchshih_dnej": 3}
    assert len(k["varianty"]) == 12 and sorted(p.stem for p in VAR.glob("AA*.json")) == IDS


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_23_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(261, 261 + len(nomera))) and len(nomera) >= 10
    for tema in ("razryv_otkr.maks", "razryv_otkr.stop", "`dop.ibs`", "`dop.shirota`", "`polosa_razryva`", "`cel`", "`okno`",
                 "`vyhod_vremya = null`", "`obe`", "10m", "1d", "`peresechenie`", "`max_bar`", "`ibs`", "`shirota`", "Р1–Р260", "801", "K36",
                 "sessii = osnovnaya", "den = osnovnaya", "bez_luchshih_dnej", "`null`", "`po_trendu`", "`dlinnye`", "I06", "`razryv_otkr_risk`"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    s = lambda sid, blok_, k, v: (lambda m: m[sid][blok_].__setitem__(k, v))
    top = lambda sid, k, v: (lambda m: m[sid].__setitem__(k, v))
    cases = [
        ("AA01", s("S1", "razryv_otkr", "maks", 5.0), ["S1"]), ("AA01", s("S2", "razryv_otkr", "maks", None), ["S2"]),
        ("AA02", s("S1", "razryv_otkr", "maks", 6.0), ["S1"]), ("AA03", s("S2", "razryv_otkr", "maks", 6.0), ["S2"]),
        ("AA01", s("S1", "razryv_otkr", "stop", 1.0), ["S1"]), ("AA02", s("S2", "razryv_otkr", "stop", 0.5), ["S2"]),
        ("AA04", s("S1", "razryv_otkr", "stop", None), ["S1"]), ("AA03", s("S1", "razryv_otkr", "stop", 0.5), ["S1"]),
        ("AA01", s("S1", "razryv_otkr", "sila", "polosa_razryva"), ["S1"]), ("AA01", s("S2", "razryv_otkr", "sila", "z"), ["S2"]),
        ("AA01", s("S1", "razryv_otkr", "okno", 60), ["S1"]), ("AA01", s("S2", "razryv_otkr", "okno", 20), ["S2"]),
        ("AA01", s("S1", "razryv_otkr", "porog", 4.0), ["S1"]), ("AA01", s("S2", "razryv_otkr", "porog", 2.0), ["S2"]),
        ("AA01", s("S1", "razryv_otkr", "cel", None), ["S1"]), ("AA01", s("S2", "razryv_otkr", "cel", 1.0), ["S2"]),
        ("AA01", s("S1", "razryv_otkr", "vyhod_vremya", "15:50"), ["S1"]),
        ("AA01", top("S1", "napravleniya", "dlinnye"), ["S1"]), ("AA01", top("S2", "napravleniya", "korotkie"), ["S2"]),
        ("AA01", top("S1", "trend", {**TREND200}), ["S1"]), ("AA01", top("S2", "tf_signala", "1d"), ["S2"]),
        ("AA01", top("S1", "sessii", "vse"), ["S1"]),
        ("AA05", s("S1", "dop", "ibs", {"porog": 0.2}), ["S1"]), ("AA06", s("S2", "dop", "ibs", {"porog": 0.1}), ["S2"]),
        ("AA08", s("S1", "dop", "ibs", {"porog": 0.1}), ["S1"]), ("AA05", lambda m: m["S2"].pop("dop"), ["S2"]),
        ("AA05", s("S1", "dop", "shirota", {"okno": 20, "porog": 2.0, "dolya_min": None, "dolya_max": 0.12}), ["S1"]),
        ("AA05", s("S1", "vhod", "porog", 1.5), ["S1"]), ("AA06", s("S2", "vhod", "porog", 1.0), ["S2"]),
        ("AA05", s("S1", "vhod", "okno", 50), ["S1"]), ("AA05", s("S2", "vhod", "baza", "otnositelno_indeksa"), ["S2"]),
        ("AA05", s("S1", "vhod", "razvorot", True), ["S1"]),
        ("AA05", s("S1", "vyhod", "max_bar", 5), ["S1"]), ("AA06", s("S2", "vyhod", "max_bar", 3), ["S2"]),
        ("AA05", s("S2", "vyhod", "pauza", 1), ["S2"]),
        ("AA05", s("S1", "vyhod", "srednyaya", {"tip": "peresechenie"}), ["S1"]), ("AA05", s("S2", "vyhod", "srednyaya", {"tip": "z", "z": 0.5}), ["S2"]),
        ("AA07", s("S1", "trend", "rezhim", "net"), ["S1"]), ("AA05", top("S2", "trend", {**TREND200}), ["S2"]),
        ("AA05", top("S2", "rynok", {"rezhim": "vyshe", "tf": "1d", "okno": 200}), ["S2"]),
        ("AA08", lambda m: m["S1"].pop("rynok"), ["S1"]), ("AA08", s("S2", "rynok", "okno", 100), ["S2"]),
        ("AA08", s("S1", "vhod", "okno", 20), ["S1"]), ("AA08", s("S2", "trend", "okno", 100), ["S2"]),
        ("AA08", s("S1", "vyhod", "max_bar", 3), ["S1"]), ("AA08", top("S2", "napravleniya", "obe"), ["S2"]),
        ("AA09", s("S1", "dop", "shirota", {"okno": 20, "porog": 2.0, "dolya_min": None, "dolya_max": 0.24}), ["S1"]),
        ("AA09", s("S2", "dop", "shirota", {"okno": 20, "porog": 2.0, "dolya_min": 0.5, "dolya_max": 0.12}), ["S2"]),
        ("AA10", s("S1", "dop", "shirota", {"okno": 20, "porog": 2.0, "dolya_min": 0.3, "dolya_max": None}), ["S1"]),
        ("AA10", s("S2", "dop", "shirota", {"okno": 20, "porog": 2.0, "dolya_min": 0.5, "dolya_max": 0.12}), ["S2"]),
        ("AA09", s("S1", "dop", "shirota", {"okno": 60, "porog": 2.0, "dolya_min": None, "dolya_max": 0.12}), ["S1"]),
        ("AA09", s("S2", "dop", "shirota", {"okno": 20, "porog": 3.0, "dolya_min": None, "dolya_max": 0.12}), ["S2"]),
        ("AA09", s("S1", "dop", "ibs", {"porog": 0.1}), ["S1"]),
        ("AA11", s("S1", "dop", "shirota", {"okno": 20, "porog": 2.0, "dolya_min": 0.3, "dolya_max": None}), ["S1"]),
        ("AA12", s("S2", "dop", "shirota", {"okno": 20, "porog": 2.0, "dolya_min": None, "dolya_max": 0.12}), ["S2"]),
        ("AA09", s("S1", "vhod", "porog", 1.5), ["S1"]), ("AA10", s("S2", "vyhod", "max_bar", 3), ["S2"]),
        ("AA09", top("S1", "trend", {**TREND200}), ["S1"]),
        ("AA01", lambda m: m.__setitem__("den", "fajl"), ["den"]), ("AA01", lambda m: m.__setitem__("dividendy", False), ["dividendy"]),
        ("AA01", lambda m: m.__setitem__("semejstvo", "ibs"), ["semejstvo"]), ("AA05", lambda m: m.__setitem__("semejstvo", "shirota"), ["semejstvo"]),
        ("AA09", lambda m: m.__setitem__("semejstvo", "razryv_otkr_risk"), ["semejstvo"]),
        ("AA01", lambda m: m.__setitem__("ogovorka", OGOV["ibs"]), ["ogovorka"]),
        ("AA01", lambda m: m.__setitem__("id", "AA02"), ["id"]), ("AA01", lambda m: m.__setitem__("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    assert sverit("AA01", zag("AA02"), rows) != []                                    # карточка другого варианта
    assert zag("AA08")["S1"]["dop"] == {"ibs": {"porog": 0.3}} and zag("AA12")["S2"]["dop"]["shirota"]["dolya_min"] == 0.3
