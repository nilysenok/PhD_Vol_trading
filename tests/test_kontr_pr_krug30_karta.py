"""K15-30, круг 30: 12 карточек `varianty/AH01.json … AH12.json` равны таблицам `KARTOCHKA_30.md`; все 12 читаются загрузчиком движка
(K46: `shok`, `vchera_z` / `vchera_polosa`, `ili`); AH09–AH12 отличаются от AF05 только названным в таблице (и `id`, `opisanie`,
`semejstvo`, `ogovorka`); хэши различны; толкования Р333… записаны.
Ожидание строится из текста карточки (разбор трёх таблиц), не из JSON кругов; AF05 берётся из файла только в тестах «отличается от».
Счёта нет: только `variant.zagruzit`, `variant.hesh`. Мутанты: подмена порога, окна, стороны, `ili`, семейства, блока — ловятся."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_30.md"
VAR = DOC / "varianty"
IDS = [f"AH{i:02d}" for i in range(1, 13)]
SEM = {"shok": "shok_bara", "vybros": "vybros_odin", "obed": "razryv_obedinenie"}
OGOV = {"shok": "вариант выброса 10-минутного бара: см. оговорку KARTOCHKA_30",
        "vybros": "вариант одиночного дневного выброса: см. оговорку KARTOCHKA_30",
        "obed": "вариант объединения сигналов разрыва: см. оговорку KARTOCHKA_30"}
SLUZH = {"id", "opisanie", "semejstvo", "ogovorka"}


def tekst():
    return KARTA.read_text(encoding="utf-8")


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", "."))


def para(s):
    a, b = s.split("/")
    return chislo(a), chislo(b)


def uslovie(s):
    """«`z` 20 / 2,0 **или** `polosa_doh` 10 / 2,0» → [(sila, okno, porog), ...]."""
    r = []
    for chast in s.split("**или**"):
        m = re.match(r"\s*`(z|polosa_doh)` (\d+) / ([\d,]+)\s*$", chast)
        assert m, s
        r.append((m.group(1), int(m.group(2)), chislo(m.group(3))))
    return r


def tablicy():
    """{id: dict(sem, ...)} — из трёх таблиц карточки."""
    t = tekst()
    a = t.split("### Одиночный выброс 10-минутного бара")[1].split("### Одиночный дневной выброс")[0]
    b = t.split("### Одиночный дневной выброс")[1].split("### Объединение сигналов разрыва")[0]
    c = t.split("### Объединение сигналов разрыва")[1].split("\nФайлы — ")[0]
    r = {}
    for sem, blk in (("shok", a), ("vybros", b), ("obed", c)):
        for ln in blk.split("\n"):
            if re.match(r"^\| AH\d\d \|", ln):
                k = kletki(ln)
                assert len(k) == (3 if sem == "obed" else 4) and k[0] not in r, ln
                if sem == "obed":
                    r[k[0]] = dict(sem=sem, s1=uslovie(k[1]), s2=uslovie(k[2]))
                else:
                    p1, p2 = para(k[1])
                    r[k[0]] = dict(sem=sem, p1=p1, p2=p2, ms=int(k[2]), x=chislo(k[3]))
    return r


def zag(hid, papka=VAR):
    return json.loads((papka / f"{hid}.json").read_text(encoding="utf-8"))


def obolochka(blok_klyuch, blok):
    return {"tf_signala": "10m", "tf_vhoda": "10m", "sessii": "osnovnaya", "napravleniya": "obe", blok_klyuch: blok,
            "trend": {"rezhim": "net"}, "vyhod": {"srednyaya": {"tip": "net"}, "atr_okno": 14, "pauza": 0},
            "parametry": {"rezhim": "postoyannye"}}


def razryv(sila, okno, porog, ili=None):
    ro = {"sila": sila, "okno": okno, "porog": porog, "maks": None, "stop": None, "cel": 0.5, "vyhod_vremya": None,
          "maks_signalov": 5, "otnositelno_indeksa": None, "otn_10": None}
    if ili:
        ro["ili"] = {"sila": ili[0], "okno": ili[1], "porog": ili[2]}
    return ro


def ozhidanie(row, sid):
    """Набор правил S1 или S2 по строке таблицы карточки и общим условиям."""
    i = 0 if sid == "S1" else 1
    sem = row["sem"]
    if sem == "shok":
        bl = {"sila": ("z", "polosa")[i], "okno": 195, "porog": (row["p1"], row["p2"])[i], "s": "11:00", "do": "17:30",
              "maks_signalov": row["ms"], "cel": 0.5, "uderzhanie": int(row["x"])}
        return obolochka("shok", bl)
    if sem == "vybros":
        bl = {"sila": ("vchera_z", "vchera_polosa")[i], "okno": 20, "porog": (row["p1"], row["p2"])[i], "cel": row["x"],
              "vyhod_vremya": None, "maks_signalov": row["ms"]}
        return obolochka("razryv_otkr", bl)
    u = row["s1" if i == 0 else "s2"]
    return obolochka("razryv_otkr", razryv(*u[0], ili=u[1] if len(u) > 1 else None))


def sverit(hid, j, rows):
    """Список расхождений карточки j (dict) с ожиданием из таблицы карточки. Пусто — равна."""
    row, bad = rows[hid], []
    sem = row["sem"]
    if j.get("id") != hid:
        bad.append("id")
    if j.get("semejstvo") != SEM[sem]:
        bad.append("semejstvo")
    if j.get("ogovorka") != OGOV[sem]:
        bad.append("ogovorka")
    op = j.get("opisanie", "")
    if hid not in op or "`den = osnovnaya`" not in op or SEM[sem] not in op:
        bad.append("opisanie")
    if j.get("den") != "osnovnaya":
        bad.append("den")
    if j.get("dividendy") is not True:
        bad.append("dividendy")
    for sid in ("S1", "S2"):
        if j.get(sid) != ozhidanie(row, sid):
            bad.append(sid)
    if set(j) - SLUZH - {"dividendy", "den", "S1", "S2"}:
        bad.append("lishnee")
    return bad


def pozdnie_varianty():
    """Варианты кругов после 30-го — по спискам KARTOCHKA_N.json с N > 30."""
    return {h for f in VAR.glob("KARTOCHKA_*.json") if int(f.stem.split("_")[1]) > 30
            for h in json.loads(f.read_text(encoding="utf-8"))["varianty"]}


def test_tablicy_12_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = tekst()
    assert "Попытки № 969–992 (12 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 969" in t and '"bez_luchshih_dnej": 3' in t
    assert "окно 195 баров; `s` 11:00, `do` 17:30; `cel` 0,5" in t and "`okno` 20; выход по закрытию дня" in t
    assert [rows[h]["sem"] for h in IDS] == ["shok"] * 4 + ["vybros"] * 4 + ["obed"] * 4
    assert [(rows[h]["p1"], rows[h]["p2"], rows[h]["ms"], rows[h]["x"]) for h in IDS[:4]] == [
        (5.0, 3.0, 1, 6), (4.0, 2.5, 1, 6), (5.0, 3.0, 3, 6), (5.0, 3.0, 1, 18)]
    assert [(rows[h]["p1"], rows[h]["p2"], rows[h]["ms"], rows[h]["x"]) for h in IDS[4:8]] == [
        (2.5, 2.5, 3, 0.5), (2.0, 2.0, 3, 0.5), (2.5, 2.5, 5, 0.25), (3.0, 3.0, 5, 0.5)]
    assert [(rows[h]["s1"], rows[h]["s2"]) for h in IDS[8:]] == [
        ([("z", 20, 2.0), ("polosa_doh", 20, 2.0)], [("polosa_doh", 20, 2.0), ("polosa_doh", 10, 2.0)]),
        ([("z", 10, 2.0)], [("polosa_doh", 10, 2.0)]),
        ([("z", 20, 2.0), ("z", 10, 2.5)], [("polosa_doh", 15, 2.0)]),
        ([("z", 15, 2.0)], [("polosa_doh", 20, 2.0), ("z", 20, 2.5)])]
    assert all(f"`{s}`" in t for s in SEM.values())


@pytest.mark.parametrize("hid", IDS)
def test_ah_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS[8:])
def test_ah09_ah12_otlichayutsya_ot_af05_tolko_nazvannym(hid):
    j, af = zag(hid), zag("AF05")
    assert set(j) == set(af) and all(j[k] == af[k] for k in set(af) - SLUZH - {"S1", "S2"})
    for sid in ("S1", "S2"):
        a, b = copy.deepcopy(j[sid]), copy.deepcopy(af[sid])
        for x in (a, b):
            for k in ("sila", "okno", "porog"):
                x["razryv_otkr"].pop(k)
            x["razryv_otkr"].pop("ili", None)
        assert a == b


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True and v.S1.sessii == v.S2.sessii == "osnovnaya"
    i = IDS.index(hid)
    if i < 4:
        assert v.S1.shok.sila == "z" and v.S2.shok.sila == "polosa" and v.S1.razryv_otkr is None
    elif i < 8:
        assert v.S1.razryv_otkr.sila == "vchera_z" and v.S2.razryv_otkr.sila == "vchera_polosa" and v.S1.shok is None
    else:
        assert v.S1.razryv_otkr.sila in ("z",) and v.S2.razryv_otkr.sila == "polosa_doh" and v.S1.shok is None


def test_heshi_12_razlichny():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 12, sorted(h.items())
    assert variant.hesh(variant.zagruzit(VAR / "AF05.json")) not in h.values()


def test_spisok_i_klyuchi_kartochki_kruga_30():
    k = json.loads((VAR / "KARTOCHKA_30.json").read_text(encoding="utf-8"))
    assert k == {"karta": 30, "varianty": IDS, "popytka_nachalo": 969, "opredelenie": "s_dividendami", "shkala": "kalendarnaya",
                 "bez_luchshih_dnej": 3}
    assert sorted(p.stem for p in VAR.glob("AH[0-9][0-9].json")) == IDS
    assert not (set(IDS) & pozdnie_varianty())


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_30_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(333, 333 + len(nomera))) and len(nomera) >= 8
    for tema in ("`shok`", "vchera_polosa", "`ili`", "`shok_bara`", "`vybros_odin`", "`razryv_obedinenie`", "`razryv_otkr`", "`cena`",
                 "Р1–Р332", "969", "K46", "AF05", "bez_luchshih_dnej", "`null`", "Последний бар дня сигнала не даёт".lower()):
        assert tema in t or tema.capitalize() in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    sh = lambda sid, k, v: (lambda m: m[sid]["shok"].__setitem__(k, v))
    ro = lambda sid, k, v: (lambda m: m[sid]["razryv_otkr"].__setitem__(k, v))
    top = lambda k, v: (lambda m: m.__setitem__(k, v))
    cases = [
        ("AH01", sh("S1", "porog", 4.0), ["S1"]), ("AH01", sh("S2", "porog", 2.5), ["S2"]), ("AH02", sh("S1", "porog", 5.0), ["S1"]),
        ("AH01", sh("S1", "okno", 78), ["S1"]), ("AH01", sh("S2", "s", "10:00"), ["S2"]), ("AH01", sh("S1", "do", "18:00"), ["S1"]),
        ("AH01", sh("S2", "maks_signalov", 3), ["S2"]), ("AH03", sh("S1", "maks_signalov", 1), ["S1"]),
        ("AH01", sh("S1", "cel", 1.0), ["S1"]), ("AH01", sh("S2", "uderzhanie", 18), ["S2"]), ("AH04", sh("S1", "uderzhanie", 6), ["S1"]),
        ("AH01", sh("S1", "sila", "polosa"), ["S1"]), ("AH01", sh("S2", "sila", "z"), ["S2"]),
        ("AH01", lambda m: m["S1"].__setitem__("napravleniya", "dlinnye"), ["S1"]),
        ("AH05", ro("S1", "porog", 2.0), ["S1"]), ("AH06", ro("S2", "porog", 2.5), ["S2"]), ("AH05", ro("S2", "okno", 60), ["S2"]),
        ("AH05", ro("S1", "sila", "z"), ["S1"]), ("AH05", ro("S2", "sila", "vchera_z"), ["S2"]),
        ("AH07", ro("S1", "cel", 0.5), ["S1"]), ("AH08", ro("S2", "cel", 0.25), ["S2"]), ("AH05", ro("S2", "maks_signalov", 5), ["S2"]),
        ("AH08", ro("S1", "maks_signalov", 3), ["S1"]), ("AH05", ro("S1", "vyhod_vremya", "12:00"), ["S1"]),
        ("AH09", ro("S1", "ili", {"sila": "polosa_doh", "okno": 10, "porog": 2.0}), ["S1"]),
        ("AH09", ro("S1", "ili", {"sila": "polosa_doh", "okno": 20, "porog": 2.5}), ["S1"]),
        ("AH09", ro("S2", "ili", {"sila": "z", "okno": 10, "porog": 2.0}), ["S2"]),
        ("AH09", lambda m: m["S2"]["razryv_otkr"].pop("ili"), ["S2"]), ("AH10", ro("S1", "ili", {"sila": "z", "okno": 20, "porog": 2.0}), ["S1"]),
        ("AH10", ro("S2", "okno", 20), ["S2"]), ("AH10", ro("S1", "porog", 2.5), ["S1"]),
        ("AH11", ro("S2", "ili", {"sila": "z", "okno": 10, "porog": 2.5}), ["S2"]), ("AH11", ro("S1", "okno", 10), ["S1"]),
        ("AH11", lambda m: m["S1"]["razryv_otkr"].pop("ili"), ["S1"]), ("AH11", ro("S2", "okno", 20), ["S2"]),
        ("AH12", ro("S1", "ili", {"sila": "z", "okno": 20, "porog": 2.5}), ["S1"]), ("AH12", ro("S2", "ili", {"sila": "z", "okno": 20, "porog": 2.0}), ["S2"]),
        ("AH12", lambda m: m["S2"]["razryv_otkr"].pop("ili"), ["S2"]), ("AH12", ro("S1", "okno", 20), ["S1"]),
        ("AH09", ro("S1", "maks_signalov", 3), ["S1"]), ("AH09", ro("S2", "cel", 1.0), ["S2"]),
        ("AH09", lambda m: m["S2"]["razryv_otkr"].__setitem__("podtverzhdenie", True), ["S2"]),
        ("AH05", top("den", "fajl"), ["den"]), ("AH05", top("dividendy", False), ["dividendy"]),
        ("AH01", top("semejstvo", "vybros_odin"), ["semejstvo"]), ("AH05", top("semejstvo", "shok_bara"), ["semejstvo"]),
        ("AH09", top("semejstvo", "vybros_odin"), ["semejstvo"]), ("AH05", top("ogovorka", OGOV["shok"]), ["ogovorka"]),
        ("AH01", top("id", "AH02"), ["id"]), ("AH01", top("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    assert sverit("AH01", zag("AH02"), rows) != [] and sverit("AH09", zag("AH10"), rows) != []
