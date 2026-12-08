"""K15-32, круг 32: 12 карточек `varianty/AJ01.json … AJ12.json` равны таблицам `KARTOCHKA_32.md`; все 12 читаются загрузчиком движка
(K48: `zapret_korotkih`, `porog_storon`, `filtr_dlinnyh`, `sila = diapazon`; K39: `ves`; K43: `ili`); S1 базы тождественна S1 AH09, S2 — S2 AF05;
AJ01 = AI02, AJ02 = AI01 плюс `zapret_korotkih`; хэши различны; толкования Р350… записаны.
Ожидание строится из текста карточки (разбор четырёх таблиц), не из JSON кругов; AH09 / AF05 / AI01 / AI02 берутся из файлов только в тестах «отличается от».
Счёта нет: только `variant.zagruzit`, `variant.hesh`. Мутанты: подмена поля, значения, стратегии, семейства — ловятся."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_32.md"
VAR = DOC / "varianty"
IDS = [f"AJ{i:02d}" for i in range(1, 13)]
SEM = {"zapret": "razryv_zapret", "storony": "razryv_porog_storon", "filtr": "razryv_filtr_dlinnyh", "proboj": "proboj_otkr"}
OGOV = {"zapret": "вариант учёта запрета коротких продаж: см. оговорку KARTOCHKA_32",
        "storony": "вариант раздельных порогов сторон: см. оговорку KARTOCHKA_32",
        "filtr": "вариант фильтра длинных сделок при разрыве: см. оговорку KARTOCHKA_32",
        "proboj": "вариант пробоя диапазона на открытии: см. оговорку KARTOCHKA_32"}
SLUZH = {"id", "opisanie", "semejstvo", "ogovorka"}
NOVYE = ("zapret_korotkih", "porog_storon", "filtr_dlinnyh")


def tekst():
    return KARTA.read_text(encoding="utf-8")


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", "."))


def tablicy():
    """{id: dict(sem, ...)} — из четырёх таблиц карточки."""
    t = tekst()
    a = t.split("### Учёт запрета коротких продаж")[1].split("### Пороги по сторонам")[0]
    b = t.split("### Пороги по сторонам")[1].split("### Фильтр длинных")[0]
    c = t.split("### Фильтр длинных")[1].split("### Пробой диапазона")[0]
    d = t.split("### Пробой диапазона")[1].split("\nФайлы — ")[0]
    r = {}
    for sem, blk, n in (("zapret", a, 2), ("storony", b, 3), ("filtr", c, 3), ("proboj", d, 3)):
        for ln in blk.split("\n"):
            if re.match(r"^\| AJ\d\d \|", ln):
                k = kletki(ln)
                assert len(k) == n and k[0] not in r, ln
                if sem == "zapret":
                    v = re.match(r"^([\d,]+) / ([\d,]+) \(как (AI\d\d)\)$", k[1])
                    assert v, ln
                    r[k[0]] = dict(sem=sem, v1=chislo(v.group(1)), v2=chislo(v.group(2)), obraz=v.group(3))
                elif sem == "storony":
                    r[k[0]] = dict(sem=sem, ps={"dlinnye": chislo(k[1]), "korotkie": chislo(k[2])})
                elif sem == "filtr":
                    r[k[0]] = dict(sem=sem, ff={"vid": k[1].strip("`"), "okno": int(k[2])})
                else:
                    r[k[0]] = dict(sem=sem, okno=int(k[1]), porog=chislo(k[2]))
    return r


def zag(hid, papka=VAR):
    return json.loads((papka / f"{hid}.json").read_text(encoding="utf-8"))


def ozhidanie(row, sid):
    """Набор правил S1 (как AH09) или S2 (как AF05) по строке таблицы карточки и общим условиям."""
    ro = {"sila": "z" if sid == "S1" else "polosa_doh", "okno": 20, "porog": 2.0, "maks": None, "stop": None, "cel": 0.5,
          "vyhod_vremya": None, "maks_signalov": 5, "otnositelno_indeksa": None, "otn_10": None}
    if sid == "S1":
        ro["ili"] = {"sila": "polosa_doh", "okno": 20, "porog": 2.0}
    m = {"tf_signala": "10m", "tf_vhoda": "10m", "sessii": "osnovnaya", "napravleniya": "obe", "razryv_otkr": ro,
         "trend": {"rezhim": "net"}, "vyhod": {"srednyaya": {"tip": "net"}, "atr_okno": 14, "pauza": 0},
         "parametry": {"rezhim": "postoyannye"}}
    sem = row["sem"]
    if sem == "zapret":
        m["ves"] = {"mnozhitel": row["v1"] if sid == "S1" else row["v2"]}
        ro["zapret_korotkih"] = True
    elif sem == "storony":
        ro["porog_storon"] = dict(row["ps"])
    elif sem == "filtr":
        ro["filtr_dlinnyh"] = dict(row["ff"])
    elif sid == "S1":
        ro.pop("ili")
        ro.update(sila="diapazon", okno=row["okno"], porog=row["porog"])
    return m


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
    """Варианты кругов после 32-го — по спискам KARTOCHKA_N.json с N > 32."""
    return {h for f in VAR.glob("KARTOCHKA_*.json") if int(f.stem.split("_")[1]) > 32
            for h in json.loads(f.read_text(encoding="utf-8"))["varianty"]}


def bez_novyh(s):
    s = copy.deepcopy(s)
    for k in NOVYE:
        s["razryv_otkr"].pop(k, None)
    s.pop("ves", None)
    return s


def test_tablicy_12_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = tekst()
    assert "Попытки № 1017–1040 (12 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 1017" in t and '"bez_luchshih_dnej": 3' in t
    assert [rows[h]["sem"] for h in IDS] == ["zapret"] * 2 + ["storony"] * 4 + ["filtr"] * 2 + ["proboj"] * 4
    assert [(rows[h]["v1"], rows[h]["v2"], rows[h]["obraz"]) for h in IDS[:2]] == [(2.0, 1.6, "AI02"), (1.7, 1.6, "AI01")]
    assert [(rows[h]["ps"]["dlinnye"], rows[h]["ps"]["korotkie"]) for h in IDS[2:6]] == [(2.5, 2.0), (2.5, 1.5), (2.0, 1.5), (3.0, 1.75)]
    assert [rows[h]["ff"] for h in IDS[6:8]] == [{"vid": "rynok", "okno": 200}, {"vid": "trend", "okno": 200}]
    assert [(rows[h]["okno"], rows[h]["porog"]) for h in IDS[8:]] == [(20, 1.0), (20, 0.0), (60, 1.0), (10, 1.5)]
    assert all(f"`{s}`" in t for s in SEM.values())


@pytest.mark.parametrize("hid", IDS)
def test_aj_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS)
def test_baza_s1_ah09_s2_af05_i_izmenenie_tolko_nazvannoe(hid):
    j, ah, af = zag(hid), zag("AH09"), zag("AF05")
    row = tablicy()[hid]
    assert set(j) == set(af) and all(j[k] == af[k] for k in set(af) - SLUZH - {"S1", "S2"})
    assert j["S2"]["razryv_otkr"]["sila"] == "polosa_doh" and j["S1"]["napravleniya"] == j["S2"]["napravleniya"] == "obe"
    assert bez_novyh(j["S2"]) == af["S2"]                        # S2 базы = S2 AF05 без названного
    if row["sem"] == "proboj":                                   # S1 — diapazon, S2 без изменений
        assert j["S2"] == af["S2"] and "ili" not in j["S1"]["razryv_otkr"]
        assert set(j["S1"]["razryv_otkr"]) == set(af["S1"]["razryv_otkr"])
        for k in ("maks_signalov", "cel", "maks", "stop"):
            assert j["S1"]["razryv_otkr"][k] == ah["S1"]["razryv_otkr"][k]
        return
    assert bez_novyh(j["S1"]) == ah["S1"]                        # S1 базы = S1 AH09 без названного
    for sid in ("S1", "S2"):
        ro = j[sid]["razryv_otkr"]
        assert {k for k in NOVYE if k in ro} == {{"zapret": "zapret_korotkih", "storony": "porog_storon", "filtr": "filtr_dlinnyh"}[row["sem"]]}
        assert (("ves" in j[sid]) is (row["sem"] == "zapret"))   # вес — только у AJ01, AJ02


@pytest.mark.parametrize("hid,obraz", [("AJ01", "AI02"), ("AJ02", "AI01")])
def test_aj01_aj02_ot_ai_tolko_zapret_korotkih(hid, obraz):
    j, ai = zag(hid), zag(obraz)
    assert set(j) == set(ai)
    for sid in ("S1", "S2"):
        ro = copy.deepcopy(j[sid]["razryv_otkr"])
        assert ro.pop("zapret_korotkih") is True
        assert ro == ai[sid]["razryv_otkr"]
        assert {k: v for k, v in j[sid].items() if k != "razryv_otkr"} == {k: v for k, v in ai[sid].items() if k != "razryv_otkr"}
    assert all(j[k] == ai[k] for k in set(ai) - SLUZH - {"S1", "S2"})


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True and v.S1.sessii == v.S2.sessii == "osnovnaya"
    i = IDS.index(hid)
    assert v.S1.razryv_otkr.sila == ("diapazon" if i >= 8 else "z") and v.S2.razryv_otkr.sila == "polosa_doh"
    assert (v.S1.razryv_otkr.ili is not None) is (i < 8) and v.S2.razryv_otkr.ili is None
    assert (v.S1.ves is not None) is (i < 2) and (v.S2.ves is not None) is (i < 2)
    for sid in (v.S1, v.S2):
        ro = sid.razryv_otkr
        assert (ro.zapret_korotkih is not None) is (i < 2)
        assert (ro.porog_storon is not None) is (2 <= i < 6)
        assert (ro.filtr_dlinnyh is not None) is (6 <= i < 8)
    assert (v.S1.razryv_otkr.okno, v.S1.razryv_otkr.porog) == ((20, 2.0) if i < 8 else [(20, 1.0), (20, 0), (60, 1.0), (10, 1.5)][i - 8])


def test_heshi_12_razlichny_i_otlichny_ot_baz():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 12, sorted(h.items())
    for baza in ("AH09", "AF05", "AI01", "AI02"):
        assert variant.hesh(variant.zagruzit(VAR / f"{baza}.json")) not in h.values()


def test_spisok_i_klyuchi_kartochki_kruga_32():
    k = json.loads((VAR / "KARTOCHKA_32.json").read_text(encoding="utf-8"))
    assert k == {"karta": 32, "varianty": IDS, "popytka_nachalo": 1017, "opredelenie": "s_dividendami", "shkala": "kalendarnaya",
                 "bez_luchshih_dnej": 3}
    assert sorted(p.stem for p in VAR.glob("AJ[0-9][0-9].json")) == IDS
    assert not (set(IDS) & pozdnie_varianty())


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_32_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(350, 350 + len(nomera))) and len(nomera) >= 8
    for tema in ("zapret_korotkih", "porog_storon", "filtr_dlinnyh", "diapazon", "обеих стратегий", "`razryv_zapret`",
                 "`razryv_porog_storon`", "`razryv_filtr_dlinnyh`", "`proboj_otkr`", "`razryv_otkr`", "Р1–Р349", "1017", "K48",
                 "AH09", "AF05", "AI01", "AI02", "bez_luchshih_dnej", "porog", "ili"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    s = lambda sid, k, v: (lambda m: m[sid]["razryv_otkr"].__setitem__(k, v))
    top = lambda k, v: (lambda m: m.__setitem__(k, v))
    ves = lambda sid, v: (lambda m: m[sid].__setitem__("ves", {"mnozhitel": v}))
    pop = lambda sid, k: (lambda m: m[sid]["razryv_otkr"].pop(k))
    napr = lambda sid, v: (lambda m: m[sid].__setitem__("napravleniya", v))
    ps = lambda sid, a, b: s(sid, "porog_storon", {"dlinnye": a, "korotkie": b})
    ff = lambda sid, v, o: s(sid, "filtr_dlinnyh", {"vid": v, "okno": o})
    cases = [
        ("AJ01", pop("S1", "zapret_korotkih"), ["S1"]), ("AJ01", pop("S2", "zapret_korotkih"), ["S2"]),
        ("AJ02", s("S1", "zapret_korotkih", False), ["S1"]), ("AJ01", ves("S1", 1.7), ["S1"]), ("AJ02", ves("S2", 2.0), ["S2"]),
        ("AJ01", lambda m: m["S2"].pop("ves"), ["S2"]), ("AJ02", pop("S1", "ili"), ["S1"]),
        ("AJ03", ps("S1", 2.0, 2.5), ["S1"]), ("AJ03", ps("S2", 2.5, 1.5), ["S2"]), ("AJ03", pop("S2", "porog_storon"), ["S2"]),
        ("AJ04", ps("S1", 2.5, 2.0), ["S1"]), ("AJ04", s("S2", "porog", 1.5), ["S2"]), ("AJ05", ps("S2", 1.5, 2.0), ["S2"]),
        ("AJ05", ps("S1", 2.0, 1.0), ["S1"]), ("AJ06", ps("S1", 3.0, 1.5), ["S1"]), ("AJ06", ps("S2", 3.5, 1.75), ["S2"]),
        ("AJ06", s("S1", "zapret_korotkih", True), ["S1"]),
        ("AJ07", ff("S1", "trend", 200), ["S1"]), ("AJ07", ff("S2", "rynok", 100), ["S2"]), ("AJ07", pop("S1", "filtr_dlinnyh"), ["S1"]),
        ("AJ08", ff("S2", "rynok", 200), ["S2"]), ("AJ08", ff("S1", "trend", 100), ["S1"]), ("AJ08", s("S2", "porog_storon", {"dlinnye": 2.0, "korotkie": 2.0}), ["S2"]),
        ("AJ09", s("S1", "okno", 60), ["S1"]), ("AJ09", s("S1", "porog", 0), ["S1"]), ("AJ09", s("S1", "sila", "z"), ["S1"]),
        ("AJ09", s("S1", "ili", {"sila": "polosa_doh", "okno": 20, "porog": 2.0}), ["S1"]), ("AJ09", s("S2", "sila", "diapazon"), ["S2"]),
        ("AJ10", s("S1", "porog", 1.0), ["S1"]), ("AJ10", s("S2", "okno", 10), ["S2"]), ("AJ11", s("S1", "okno", 20), ["S1"]),
        ("AJ11", s("S1", "porog", 1.5), ["S1"]), ("AJ12", s("S1", "okno", 20), ["S1"]), ("AJ12", s("S1", "porog", 1.0), ["S1"]),
        ("AJ12", s("S2", "porog", 1.5), ["S2"]),
        ("AJ05", s("S1", "maks_signalov", 3), ["S1"]), ("AJ05", s("S2", "cel", 1.0), ["S2"]), ("AJ05", s("S2", "vyhod_vremya", "12:00"), ["S2"]),
        ("AJ05", s("S1", "ili", {"sila": "polosa_doh", "okno": 10, "porog": 2.0}), ["S1"]), ("AJ05", s("S2", "okno", 60), ["S2"]),
        ("AJ05", napr("S1", "dlinnye"), ["S1"]), ("AJ05", napr("S2", "korotkie"), ["S2"]),
        ("AJ05", top("den", "fajl"), ["den"]), ("AJ05", top("dividendy", False), ["dividendy"]),
        ("AJ01", top("semejstvo", "razryv_porog_storon"), ["semejstvo"]), ("AJ03", top("semejstvo", "razryv_zapret"), ["semejstvo"]),
        ("AJ07", top("semejstvo", "proboj_otkr"), ["semejstvo"]), ("AJ09", top("ogovorka", OGOV["filtr"]), ["ogovorka"]),
        ("AJ01", top("id", "AJ02"), ["id"]), ("AJ01", top("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    assert sverit("AJ01", zag("AJ02"), rows) != [] and sverit("AJ03", zag("AJ04"), rows) != []
