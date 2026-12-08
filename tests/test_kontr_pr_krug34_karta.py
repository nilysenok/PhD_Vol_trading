"""K15-34, круг 34: 11 карточек `varianty/AL01.json … AL11.json` равны таблицам `KARTOCHKA_34.md`; все 11 читаются загрузчиком движка
(K50: `maks_signalov_storony`, `cel_storon`, `povtor`, `vtoroj_den` вместе с `ves.mnozhitel`; K48: `zapret_korotkih`, `porog_storon`; K39: `ves`; K43: `ili`);
база = AK01 без веса (= AK12 с `maks_signalov` 5), отличие — только названное; хэши различны; толкования Р366… записаны.
Ожидание строится из текста карточки (разбор четырёх таблиц), не из JSON кругов; AK01 / AK12 берутся из файлов только в тесте «отличается от».
Счёта нет: только `variant.zagruzit`, `variant.hesh`. Мутанты: подмена поля, значения, стратегии, семейства — ловятся."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_34.md"
VAR = DOC / "varianty"
IDS = [f"AL{i:02d}" for i in range(1, 12)]
SEM = {"ves": "razryv_storon_ves", "odin": "razryv_odin_storony", "cel": "razryv_cel_storon", "povtor": "razryv_povtor"}
OGOV = {"ves": "вариант веса до границы просадки: см. оговорку KARTOCHKA_34",
        "odin": "вариант одиночности по стороне: см. оговорку KARTOCHKA_34",
        "cel": "вариант цели по сторонам: см. оговорку KARTOCHKA_34",
        "povtor": "вариант повторного входа: см. оговорку KARTOCHKA_34"}
SLUZH = {"id", "opisanie", "semejstvo", "ogovorka"}
NOVYE = ("maks_signalov_storony", "cel_storon", "povtor", "vtoroj_den")


def tekst():
    return KARTA.read_text(encoding="utf-8")


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", "."))


def strok(blk, n):
    out = []
    for ln in blk.split("\n"):
        if re.match(r"^\| AL\d\d \|", ln):
            k = kletki(ln)
            assert len(k) == n, ln
            out.append(k)
    return out


def tablicy():
    """{id: dict(sem, ...)} — из четырёх таблиц карточки."""
    t = tekst()
    a = t.split("### Вес (семейство")[1].split("### Одиночность по стороне")[0]
    b = t.split("### Одиночность по стороне")[1].split("### Цель по сторонам")[0]
    c = t.split("### Цель по сторонам")[1].split("### Повторный вход")[0]
    d = t.split("### Повторный вход")[1].split("\nФайлы — ")[0]
    r = {}
    for k in strok(a, 3):
        m = re.match(r"^([\d,]+) / ([\d,]+)$", k[2])
        assert m, k
        vtor = k[1] == "`vtoroj_den` = `dobavit`"
        assert vtor or k[1] == "—", k
        r[k[0]] = dict(sem="ves", v1=chislo(m.group(1)), v2=chislo(m.group(2)), vtor=vtor)
    for k in strok(b, 2):
        r[k[0]] = dict(sem="odin", n=int(k[1]))
    for k in strok(c, 3):
        r[k[0]] = dict(sem="cel", a=chislo(k[1]), b=chislo(k[2]))
    for k in strok(d, 2):
        r[k[0]] = dict(sem="povtor", n=int(k[1]))
    return r


def zag(hid, papka=VAR):
    return json.loads((papka / f"{hid}.json").read_text(encoding="utf-8"))


def ozhidanie(row, sid):
    """Набор правил S1 / S2: база (AJ03 плюс `zapret_korotkih`) плюс названное в строке таблицы карточки."""
    ro = {"sila": "z" if sid == "S1" else "polosa_doh", "okno": 20, "porog": 2.0, "maks": None, "stop": None, "cel": 0.5,
          "vyhod_vremya": None, "maks_signalov": 5, "otnositelno_indeksa": None, "otn_10": None}
    if sid == "S1":
        ro["ili"] = {"sila": "polosa_doh", "okno": 20, "porog": 2.0}
    ro["porog_storon"] = {"dlinnye": 2.5, "korotkie": 2.0}
    ro["zapret_korotkih"] = True
    m = {"tf_signala": "10m", "tf_vhoda": "10m", "sessii": "osnovnaya", "napravleniya": "obe", "razryv_otkr": ro,
         "trend": {"rezhim": "net"}, "vyhod": {"srednyaya": {"tip": "net"}, "atr_okno": 14, "pauza": 0},
         "parametry": {"rezhim": "postoyannye"}}
    sem = row["sem"]
    if sem == "ves":
        m["ves"] = {"mnozhitel": row["v1"] if sid == "S1" else row["v2"]}
        if row["vtor"]:
            ro["vtoroj_den"] = "dobavit"
    elif sem == "odin":
        ro["maks_signalov"] = None
        ro["maks_signalov_storony"] = row["n"]
    elif sem == "cel":
        ro["cel_storon"] = {"dlinnye": row["a"], "korotkie": row["b"]}
    else:
        ro["povtor"] = row["n"]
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
    """Варианты кругов после 34-го — по спискам KARTOCHKA_N.json с N > 34."""
    return {h for f in VAR.glob("KARTOCHKA_*.json") if int(f.stem.split("_")[1]) > 34
            for h in json.loads(f.read_text(encoding="utf-8"))["varianty"]}


def bez_novyh(s):
    s = copy.deepcopy(s)
    for k in NOVYE:
        s["razryv_otkr"].pop(k, None)
    s["razryv_otkr"].pop("cel_storon", None)
    s["razryv_otkr"]["maks_signalov"] = 5
    s.pop("ves", None)
    return s


def test_tablicy_11_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = tekst()
    assert "Попытки № 1065–1086 (11 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 1065" in t and '"bez_luchshih_dnej": 3' in t
    assert [rows[h]["sem"] for h in IDS] == ["ves"] * 3 + ["odin"] * 3 + ["cel"] * 3 + ["povtor"] * 2
    assert [(rows[h]["v1"], rows[h]["v2"], rows[h]["vtor"]) for h in IDS[:3]] == [(2.5, 2.1, False), (1.7, 1.55, True), (2.2, 1.8, True)]
    assert [rows[h]["n"] for h in IDS[3:6]] == [2, 3, 5]
    assert [(rows[h]["a"], rows[h]["b"]) for h in IDS[6:9]] == [(0.5, 0.75), (0.5, 1.0), (0.25, 0.5)]
    assert [rows[h]["n"] for h in IDS[9:]] == [1, 2]
    assert all(f"`{s}`" in t for s in SEM.values() if s != "razryv_storon_ves") and "`razryv_storon_ves`" in t


@pytest.mark.parametrize("hid", IDS)
def test_al_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS)
def test_baza_ak01_bez_vesa_i_izmenenie_tolko_nazvannoe(hid):
    j, ak, ak12 = zag(hid), zag("AK01"), zag("AK12")
    row = tablicy()[hid]
    assert set(j) == set(ak) and all(j[k] == ak[k] for k in set(ak) - SLUZH - {"S1", "S2"})
    for sid in ("S1", "S2"):
        s = bez_novyh(j[sid])
        ref = bez_novyh(ak[sid])
        assert s == ref                                                   # база: AK01 без веса и без новых полей
        assert s == bez_novyh(ak12[sid])                                  # = AK12 с maks_signalov 5
        ro = j[sid]["razryv_otkr"]
        nazv = {"odin": {"maks_signalov_storony"}, "cel": {"cel_storon"}, "povtor": {"povtor"}}.get(row["sem"], set())
        if row["sem"] == "ves" and row["vtor"]:
            nazv = {"vtoroj_den"}
        assert {k for k in NOVYE if k in ro} == nazv
        assert (("ves" in j[sid]) is (row["sem"] == "ves"))             # вес — только AL01–AL03
        assert ro["cel"] == 0.5                                          # cel блока — обязателен, при cel_storon не используется


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True and v.S1.sessii == v.S2.sessii == "osnovnaya"
    i = IDS.index(hid)
    assert v.S1.razryv_otkr.sila == "z" and v.S2.razryv_otkr.sila == "polosa_doh"
    assert v.S1.razryv_otkr.ili is not None and v.S2.razryv_otkr.ili is None
    assert (v.S1.ves is not None) is (i < 3) and (v.S2.ves is not None) is (i < 3)
    for sid in (v.S1, v.S2):
        ro = sid.razryv_otkr
        assert ro.zapret_korotkih is not None and ro.porog_storon is not None
        assert (ro.maks_signalov_storony is not None) is (3 <= i < 6)
        assert (ro.maks_signalov is None) is (3 <= i < 6)
        assert (ro.cel_storon is not None) is (6 <= i < 9)
        assert (ro.povtor is not None) is (i >= 9)
        assert (ro.vtoroj_den is not None) is (i in (1, 2))
        assert ro.uderzhanie_dnej is None and ro.cel == 0.5
    rows = tablicy()[hid]
    if rows["sem"] == "odin":
        assert v.S1.razryv_otkr.maks_signalov_storony == rows["n"] == v.S2.razryv_otkr.maks_signalov_storony
    if rows["sem"] == "cel":
        assert (v.S2.razryv_otkr.cel_storon.dlinnye, v.S2.razryv_otkr.cel_storon.korotkie) == (rows["a"], rows["b"])
    if rows["sem"] == "povtor":
        assert v.S1.razryv_otkr.povtor == rows["n"] == v.S2.razryv_otkr.povtor
    if rows["sem"] == "ves":
        assert (v.S1.ves.mnozhitel, v.S2.ves.mnozhitel) == (rows["v1"], rows["v2"])


def test_heshi_11_razlichny_i_otlichny_ot_baz():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 11, sorted(h.items())
    for baza in ("AJ03", "AK01", "AK02", "AK12"):
        assert variant.hesh(variant.zagruzit(VAR / f"{baza}.json")) not in h.values()


def test_spisok_i_klyuchi_kartochki_kruga_34():
    k = json.loads((VAR / "KARTOCHKA_34.json").read_text(encoding="utf-8"))
    assert k == {"karta": 34, "varianty": IDS, "popytka_nachalo": 1065, "opredelenie": "s_dividendami", "shkala": "kalendarnaya",
                 "bez_luchshih_dnej": 3}
    assert sorted(p.stem for p in VAR.glob("AL[0-9][0-9].json")) == IDS
    assert not (set(IDS) & pozdnie_varianty())


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_34_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(366, 366 + len(nomera))) and len(nomera) >= 7
    for tema in ("maks_signalov_storony", "cel_storon", "povtor", "vtoroj_den", "zapret_korotkih", "porog_storon", "обеих стратегий",
                 "`razryv_storon_ves`", "`razryv_odin_storony`", "`razryv_cel_storon`", "`razryv_povtor`",
                 "`razryv_otkr`", "Р1–Р365", "1065", "K50", "AK01", "AK12", "AJ03", "bez_luchshih_dnej", "porog", "ili"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    s = lambda sid, k, v: (lambda m: m[sid]["razryv_otkr"].__setitem__(k, v))
    top = lambda k, v: (lambda m: m.__setitem__(k, v))
    ves = lambda sid, v: (lambda m: m[sid].__setitem__("ves", v))
    pop = lambda sid, k: (lambda m: m[sid]["razryv_otkr"].pop(k))
    napr = lambda sid, v: (lambda m: m[sid].__setitem__("napravleniya", v))
    cases = [
        ("AL01", ves("S1", {"mnozhitel": 2.2}), ["S1"]), ("AL01", ves("S2", {"mnozhitel": 1.8}), ["S2"]),
        ("AL01", s("S1", "vtoroj_den", "dobavit"), ["S1"]), ("AL01", lambda m: m["S2"].pop("ves"), ["S2"]),
        ("AL02", ves("S1", {"mnozhitel": 2.2}), ["S1"]), ("AL02", pop("S2", "vtoroj_den"), ["S2"]),
        ("AL02", s("S1", "vtoroj_den", "tolko"), ["S1"]), ("AL03", ves("S2", {"mnozhitel": 1.55}), ["S2"]),
        ("AL03", pop("S1", "vtoroj_den"), ["S1"]), ("AL03", s("S2", "zapret_korotkih", False), ["S2"]),
        ("AL04", s("S1", "maks_signalov_storony", 3), ["S1"]), ("AL04", s("S2", "maks_signalov", 5), ["S2"]),
        ("AL04", pop("S1", "maks_signalov_storony"), ["S1"]), ("AL05", s("S2", "maks_signalov_storony", 2), ["S2"]),
        ("AL05", s("S1", "maks_signalov", 3), ["S1"]), ("AL06", s("S1", "maks_signalov_storony", 7), ["S1"]),
        ("AL06", ves("S2", {"mnozhitel": 1.0}), ["S2"]), ("AL06", s("S2", "porog_storon", {"dlinnye": 2.0, "korotkie": 2.5}), ["S2"]),
        ("AL07", s("S1", "cel_storon", {"dlinnye": 0.75, "korotkie": 0.5}), ["S1"]),
        ("AL07", s("S2", "cel_storon", {"dlinnye": 0.5, "korotkie": 1.0}), ["S2"]), ("AL07", pop("S1", "cel_storon"), ["S1"]),
        ("AL08", s("S1", "cel_storon", {"dlinnye": 1.0, "korotkie": 0.5}), ["S1"]), ("AL08", s("S2", "cel", 1.0), ["S2"]),
        ("AL09", s("S2", "cel_storon", {"dlinnye": 0.5, "korotkie": 0.25}), ["S2"]),
        ("AL09", s("S1", "cel_storon", {"dlinnye": 0.25, "korotkie": 0.75}), ["S1"]), ("AL09", pop("S2", "cel_storon"), ["S2"]),
        ("AL10", s("S1", "povtor", 2), ["S1"]), ("AL10", pop("S2", "povtor"), ["S2"]), ("AL10", s("S2", "vtoroj_den", "dobavit"), ["S2"]),
        ("AL11", s("S2", "povtor", 1), ["S2"]), ("AL11", s("S1", "povtor", 3), ["S1"]), ("AL11", s("S1", "ili", None), ["S1"]),
        ("AL11", s("S2", "vyhod_vremya", "12:00"), ["S2"]), ("AL11", s("S1", "porog", 1.5), ["S1"]),
        ("AL06", napr("S1", "dlinnye"), ["S1"]), ("AL07", napr("S2", "korotkie"), ["S2"]),
        ("AL06", top("den", "fajl"), ["den"]), ("AL06", top("dividendy", False), ["dividendy"]),
        ("AL01", top("semejstvo", "razryv_povtor"), ["semejstvo"]), ("AL04", top("semejstvo", "razryv_storon_ves"), ["semejstvo"]),
        ("AL07", top("semejstvo", "razryv_odin_storony"), ["semejstvo"]), ("AL10", top("ogovorka", OGOV["cel"]), ["ogovorka"]),
        ("AL01", top("id", "AL02"), ["id"]), ("AL01", top("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    assert sverit("AL01", zag("AL02"), rows) != [] and sverit("AL04", zag("AL05"), rows) != []
    assert sverit("AL07", zag("AL08"), rows) != [] and sverit("AL10", zag("AL11"), rows) != []
