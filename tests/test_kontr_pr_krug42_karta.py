"""K15-42, круг 42: 9 карточек `varianty/AT01.json … AT09.json` равны таблицам `KARTOCHKA_42.md`; все 9 читаются загрузчиком движка
(K59: `ves.tormoz`, `razryv_otkr.otrasl_odin`, `razryv_otkr.vchera_obem`; K56: `ves.posle`; K55: `zapas_do_celi`; K48: `zapret_korotkih`, `porog_storon`);
база = AR01 (всё его содержимое); отличие — одно поле по карточке, у обеих стратегий (у AT01, AT02 — ещё вес 3,0 / 2,5);
хэши различны; толкования Р425… записаны.
Ожидание строится из текста карточки (разбор трёх таблиц), не из JSON кругов; AR01 берётся из файла только в тестах «база».
Счёта нет: только `variant.zagruzit`, `variant.hesh`. Мутанты: подмена поля, значения, режима, веса, стратегии, семейства — ловятся."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_42.md"
VAR = DOC / "varianty"
IDS = [f"AT{i:02d}" for i in range(1, 10)]
SEM = {"tz": "razryv_tormoz", "ot": "razryv_otrasl_odin", "vo": "razryv_vchera_obem"}
OGOV = {"tz": "вариант тормоза по просадке: см. оговорку KARTOCHKA_42",
        "ot": "вариант одиночности в отрасли: см. оговорку KARTOCHKA_42",
        "vo": "вариант отбора по вчерашнему объёму: см. оговорку KARTOCHKA_42"}
SLUZH = {"id", "opisanie", "semejstvo", "ogovorka"}
SEMID = ["tz"] * 3 + ["ot"] * 3 + ["vo"] * 3
POSLE = {"ishod": "ubytok", "dnej": 2, "koef": 0.5}


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", "."))


def strok(blk):
    return [kletki(ln) for ln in blk.split("\n") if re.match(r"^\| AT\d\d \|", ln)]


def tablicy():
    """{id: dict(sem, ...)} — из трёх таблиц карточки."""
    t = KARTA.read_text(encoding="utf-8")
    a = t.split("### Тормоз по просадке (семейство")[1].split("### Одиночность в отрасли (семейство")[0]
    b = t.split("### Одиночность в отрасли (семейство")[1].split("### Вчерашний объём (семейство")[0]
    c = t.split("### Вчерашний объём (семейство")[1].split("\nФайлы —")[0]
    r = {}
    for k in strok(a):
        m = re.match(r"^([\d,]+) / ([\d,]+)$", k[1])
        assert len(k) == 4 and m, k
        r[k[0]] = dict(sem="tz", v1=chislo(m.group(1)), v2=chislo(m.group(2)), d=chislo(k[2]), q=chislo(k[3]))
    for k in strok(b):
        assert len(k) == 3 and k[2].strip("`") in ("odin", "vmeste"), k
        r[k[0]] = dict(sem="ot", porog=chislo(k[1]), rezhim=k[2].strip("`"))
    for k in strok(c):
        m = re.match(r"^`(maks|min)` ([\d,]+)$", k[1])
        assert len(k) == 2 and m, k
        r[k[0]] = dict(sem="vo", kl=m.group(1), q=chislo(m.group(2)))
    return r


def zag(hid):
    return json.loads((VAR / f"{hid}.json").read_text(encoding="utf-8"))


def ozhidanie(row, sid):
    """Набор правил S1 / S2: всё из AR01 плюс названное в строке — у обеих стратегий."""
    i = 0 if sid == "S1" else 1
    ro = {"sila": "z" if sid == "S1" else "polosa_doh", "okno": 20, "porog": 2.0, "maks": None, "stop": None, "cel": 0.5,
          "vyhod_vremya": None, "maks_signalov": 5, "otnositelno_indeksa": None, "otn_10": None}
    if sid == "S1":
        ro["ili"] = {"sila": "polosa_doh", "okno": 20, "porog": 2.0}
    ro["porog_storon"] = {"dlinnye": 2.5, "korotkie": 2.0}
    ro["zapret_korotkih"] = True
    ro["zapas_do_celi"] = 0.3
    ves = {"mnozhitel": [2.6, 2.2][i], "posle": dict(POSLE)}
    sem = row["sem"]
    if sem == "tz":
        ves["mnozhitel"] = [row["v1"], row["v2"]][i]
        ves["tormoz"] = {"prosadka": row["d"], "koef": row["q"]}
    elif sem == "ot":
        ro["otrasl_odin"] = {"gruppy": "otrasli", "porog": row["porog"], "rezhim": row["rezhim"]}
    else:
        ro["vchera_obem"] = {"okno": 20, row["kl"]: row["q"]}
    return {"tf_signala": "10m", "tf_vhoda": "10m", "sessii": "osnovnaya", "napravleniya": "obe", "razryv_otkr": ro,
            "ves": ves, "trend": {"rezhim": "net"}, "vyhod": {"srednyaya": {"tip": "net"}, "atr_okno": 14, "pauza": 0},
            "parametry": {"rezhim": "postoyannye"}}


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
    """Варианты кругов после 42-го — по спискам KARTOCHKA_N.json с N > 42."""
    return {h for f in VAR.glob("KARTOCHKA_*.json") if int(f.stem.split("_")[1]) > 42
            for h in json.loads(f.read_text(encoding="utf-8"))["varianty"]}


def test_tablicy_9_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = KARTA.read_text(encoding="utf-8")
    assert "Попытки № 1221–1238 (9 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 1221" in t and '"bez_luchshih_dnej": 3' in t
    assert [rows[h]["sem"] for h in IDS] == SEMID
    assert [(rows[h]["v1"], rows[h]["v2"], rows[h]["d"], rows[h]["q"]) for h in IDS[:3]] == [
        (3.0, 2.5, 1.0, 0.5), (3.0, 2.5, 2.0, 0.5), (2.6, 2.2, 1.0, 0.5)]
    assert [(rows[h]["porog"], rows[h]["rezhim"]) for h in IDS[3:6]] == [(1.0, "odin"), (1.5, "odin"), (1.0, "vmeste")]
    assert [(rows[h]["kl"], rows[h]["q"]) for h in IDS[6:]] == [("maks", 1.5), ("maks", 2.0), ("min", 1.5)]


@pytest.mark.parametrize("hid", IDS)
def test_at_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS)
def test_baza_ar01_vse_polya(hid):
    """Всё, что есть в AR01, есть в варианте (вес — кроме AT01, AT02); отличие — одно поле по карточке."""
    j, ar = zag(hid), zag("AR01")
    assert set(j) == set(ar) and all(j[k] == ar[k] for k in set(ar) - SLUZH - {"S1", "S2"})
    sem = tablicy()[hid]["sem"]
    novoe = {"tz": None, "ot": "otrasl_odin", "vo": "vchera_obem"}[sem]
    for i, sid in enumerate(("S1", "S2")):
        ro, ro0 = j[sid]["razryv_otkr"], ar[sid]["razryv_otkr"]
        assert all(ro[k] == v for k, v in ro0.items())
        assert set(ro) - set(ro0) == ({novoe} if novoe else set())
        for k in ("trend", "vyhod", "parametry", "tf_signala", "tf_vhoda", "sessii", "napravleniya"):
            assert j[sid][k] == ar[sid][k]
        ves, ves0 = j[sid]["ves"], ar[sid]["ves"]
        assert ves["posle"] == ves0["posle"] == POSLE
        assert (ves["tormoz"] is not None) if sem == "tz" else "tormoz" not in ves
        assert ves["mnozhitel"] == ([3.0, 2.5][i] if hid in ("AT01", "AT02") else ves0["mnozhitel"])
        assert ro["zapas_do_celi"] == 0.3 and ro["zapret_korotkih"] is True and ro["maks_signalov"] == 5
        assert ro["porog_storon"] == {"dlinnye": 2.5, "korotkie": 2.0}
    assert j["S1"]["razryv_otkr"]["ili"] == ar["S1"]["razryv_otkr"]["ili"] and "ili" not in j["S2"]["razryv_otkr"]


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True and v.S1.sessii == v.S2.sessii == "osnovnaya"
    row = tablicy()[hid]
    for i, s in enumerate((v.S1, v.S2)):
        ro = s.razryv_otkr
        assert ro.zapret_korotkih is not None and ro.porog_storon is not None and ro.zapas_do_celi == 0.3 and ro.maks_signalov == 5
        assert (s.ves.posle.ishod, s.ves.posle.dnej, s.ves.posle.koef) == ("ubytok", 2, 0.5)
        assert (ro.ili is not None) == (i == 0)
        if row["sem"] == "tz":
            assert s.ves.mnozhitel == [row["v1"], row["v2"]][i]
            assert (s.ves.tormoz.prosadka, s.ves.tormoz.koef) == (row["d"], row["q"])
        else:
            assert s.ves.mnozhitel == [2.6, 2.2][i] and s.ves.tormoz is None
        if row["sem"] == "ot":
            assert (ro.otrasl_odin.gruppy, ro.otrasl_odin.porog, ro.otrasl_odin.rezhim) == ("otrasli", row["porog"], row["rezhim"])
        else:
            assert ro.otrasl_odin is None
        if row["sem"] == "vo":
            assert ro.vchera_obem.okno == 20 and getattr(ro.vchera_obem, row["kl"]) == row["q"]
            assert getattr(ro.vchera_obem, {"maks": "min", "min": "maks"}[row["kl"]]) is None
        else:
            assert ro.vchera_obem is None


def test_heshi_9_razlichny_i_otlichny_ot_baz():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 9, sorted(h.items())
    for baza in ("AJ03", "AK01", "AK12", "AL01", "AM01", "AP07", "AQ08", "AR01", "AR02", "AR09", "AS01", "AS04", "AS07"):
        assert variant.hesh(variant.zagruzit(VAR / f"{baza}.json")) not in h.values()


def test_spisok_i_klyuchi_kartochki_kruga_42():
    k = json.loads((VAR / "KARTOCHKA_42.json").read_text(encoding="utf-8"))
    assert k == {"karta": 42, "varianty": IDS, "popytka_nachalo": 1221, "opredelenie": "s_dividendami", "shkala": "kalendarnaya",
                 "bez_luchshih_dnej": 3}
    assert sorted(p.stem for p in VAR.glob("AT[0-9][0-9].json")) == IDS
    assert not (set(IDS) & pozdnie_varianty())


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_42_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(425, 425 + len(nomera))) and len(nomera) >= 7
    for tema in ("tormoz", "otrasl_odin", "vchera_obem", "zapas_do_celi", "zapret_korotkih", "porog_storon", "обеих стратегий", "mnozhitel",
                 "AR01", "`razryv_tormoz`", "`razryv_otrasl_odin`", "`razryv_vchera_obem`", "`razryv_otkr`", "Р1–Р424", "1221", "K59",
                 "AJ03", "bez_luchshih_dnej", "3,0", "2,5", "2,6", "2,2", "≤ 17"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    ro = lambda sid, k, v: (lambda m: m[sid]["razryv_otkr"].__setitem__(k, v))
    ves = lambda sid, v: (lambda m: m[sid].__setitem__("ves", v))
    top = lambda k, v: (lambda m: m.__setitem__(k, v))
    pop = lambda sid, k: (lambda m: m[sid]["razryv_otkr"].pop(k))
    vp = lambda sid, k, v: (lambda m: m[sid]["ves"].__setitem__(k, v))
    oo = lambda p, r: {"gruppy": "otrasli", "porog": p, "rezhim": r}
    cases = [
        ("AT01", vp("S1", "tormoz", {"prosadka": 2.0, "koef": 0.5}), ["S1"]), ("AT01", vp("S2", "tormoz", {"prosadka": 1.0, "koef": 0.25}), ["S2"]),
        ("AT01", vp("S1", "mnozhitel", 2.6), ["S1"]), ("AT01", vp("S2", "mnozhitel", 2.2), ["S2"]),
        ("AT01", lambda m: m["S2"]["ves"].pop("tormoz"), ["S2"]), ("AT01", vp("S1", "posle", {"ishod": "ubytok", "dnej": 2, "koef": 0.75}), ["S1"]),
        ("AT02", vp("S1", "tormoz", {"prosadka": 1.0, "koef": 0.5}), ["S1"]), ("AT02", vp("S2", "mnozhitel", 3.0), ["S2"]),
        ("AT02", ro("S1", "otrasl_odin", oo(1.0, "odin")), ["S1"]),
        ("AT03", vp("S1", "mnozhitel", 3.0), ["S1"]), ("AT03", vp("S2", "tormoz", {"prosadka": 1.0, "koef": 0.75}), ["S2"]),
        ("AT03", ves("S2", {"mnozhitel": 2.2, "posle": POSLE}), ["S2"]),
        ("AT04", ro("S1", "otrasl_odin", oo(1.0, "vmeste")), ["S1"]), ("AT04", ro("S2", "otrasl_odin", oo(1.5, "odin")), ["S2"]),
        ("AT04", ro("S2", "otrasl_odin", {"gruppy": "pary", "porog": 1.0, "rezhim": "odin"}), ["S2"]), ("AT04", pop("S1", "otrasl_odin"), ["S1"]),
        ("AT04", ro("S1", "ili", None), ["S1"]),
        ("AT05", ro("S1", "otrasl_odin", oo(1.0, "odin")), ["S1"]), ("AT05", ro("S2", "otrasl_odin", oo(1.5, "vmeste")), ["S2"]),
        ("AT05", vp("S2", "tormoz", {"prosadka": 1.0, "koef": 0.5}), ["S2"]),
        ("AT06", ro("S1", "otrasl_odin", oo(1.0, "odin")), ["S1"]), ("AT06", ro("S2", "otrasl_odin", oo(1.5, "vmeste")), ["S2"]),
        ("AT06", ro("S2", "zapret_korotkih", False), ["S2"]),
        ("AT07", ro("S1", "vchera_obem", {"okno": 20, "maks": 2.0}), ["S1"]), ("AT07", ro("S2", "vchera_obem", {"okno": 20, "min": 1.5}), ["S2"]),
        ("AT07", ro("S1", "vchera_obem", {"okno": 10, "maks": 1.5}), ["S1"]),
        ("AT08", ro("S2", "vchera_obem", {"okno": 20, "maks": 1.5}), ["S2"]), ("AT08", pop("S1", "vchera_obem"), ["S1"]),
        ("AT09", ro("S1", "vchera_obem", {"okno": 20, "maks": 1.5}), ["S1"]), ("AT09", ro("S2", "vchera_obem", {"okno": 20, "min": 2.0}), ["S2"]),
        ("AT09", ro("S2", "vchera_obem", {"okno": 20, "min": 1.5, "maks": 2.0}), ["S2"]),
        ("AT09", pop("S1", "zapas_do_celi"), ["S1"]), ("AT09", ro("S2", "maks_signalov", 7), ["S2"]),
        ("AT09", ro("S1", "porog_storon", {"dlinnye": 2.0, "korotkie": 2.0}), ["S1"]),
        ("AT07", lambda m: m["S1"].__setitem__("napravleniya", "dlinnye"), ["S1"]),
        ("AT06", top("den", "fajl"), ["den"]), ("AT06", top("dividendy", False), ["dividendy"]),
        ("AT01", top("semejstvo", "razryv_otrasl_odin"), ["semejstvo"]), ("AT04", top("semejstvo", "razryv_tormoz_x"), ["semejstvo"]),
        ("AT07", top("ogovorka", OGOV["ot"]), ["ogovorka"]), ("AT01", top("id", "AT02"), ["id"]),
        ("AT01", top("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    for a, b in (("AT01", "AT02"), ("AT01", "AT03"), ("AT04", "AT05"), ("AT04", "AT06"), ("AT07", "AT08"), ("AT07", "AT09"), ("AT03", "AT06")):
        assert sverit(a, zag(b), rows) != []
