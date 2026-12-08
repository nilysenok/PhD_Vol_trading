"""K15-41, круг 41: 9 карточек `varianty/AS01.json … AS09.json` равны таблицам `KARTOCHKA_41.md`; все 9 читаются загрузчиком движка
(K58: `razryv_otkr.porog_sigma`, `ili` с `sila = kvantil`, `razryv_otkr.cel_sigma`; K56: `ves.posle`; K55: `zapas_do_celi`; K48: `zapret_korotkih`, `porog_storon`);
база = AR01 (всё его содержимое); отличие — одно поле по карточке, у обеих стратегий; в AS04–AS06 у S1 прежнее `ili` заменено, у S2 добавлено;
хэши различны; толкования Р418… записаны.
Ожидание строится из текста карточки (разбор трёх таблиц), не из JSON кругов; AR01 берётся из файла только в тестах «база».
Счёта нет: только `variant.zagruzit`, `variant.hesh`. Мутанты: подмена поля, значения, класса, стратегии, семейства — ловятся."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_41.md"
VAR = DOC / "varianty"
IDS = [f"AS{i:02d}" for i in range(1, 10)]
SEM = {"ps": "razryv_porog_sigma", "kv": "razryv_kvantil", "cs": "razryv_cel_sigma"}
OGOV = {"ps": "вариант порога по классу σ бумаги: см. оговорку KARTOCHKA_41",
        "kv": "вариант порога по собственной истории разрывов: см. оговорку KARTOCHKA_41",
        "cs": "вариант цели по классу σ бумаги: см. оговорку KARTOCHKA_41"}
SLUZH = {"id", "opisanie", "semejstvo", "ogovorka"}
SEMID = ["ps"] * 3 + ["kv"] * 3 + ["cs"] * 3
KLASS = {"высокая": "vysokaya", "низкая": "nizkaya"}


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", "."))


def strok(blk):
    return [kletki(ln) for ln in blk.split("\n") if re.match(r"^\| AS\d\d \|", ln)]


def tablicy():
    """{id: dict(sem, ...)} — из трёх таблиц карточки."""
    t = KARTA.read_text(encoding="utf-8")
    a = t.split("### Пороги по классу σ (семейство")[1].split("### Порог по собственной истории")[0]
    b = t.split("### Порог по собственной истории (семейство")[1].split("### Цель по классу σ")[0]
    c = t.split("### Цель по классу σ (семейство")[1].split("\nФайлы —")[0]
    r = {}
    for k in strok(a):
        assert len(k) == 4 and k[1] in KLASS, k
        r[k[0]] = dict(sem="ps", klass=KLASS[k[1]], dl=chislo(k[2]), ko=chislo(k[3]))
    for k in strok(b):
        m = re.match(r"^([\d,]+) / ([\d,]+)$", k[1].strip("`"))
        assert m and len(k) == 2, k
        r[k[0]] = dict(sem="kv", ql=chislo(m.group(1)), qs=chislo(m.group(2)))
    for k in strok(c):
        assert len(k) == 3 and k[1] in KLASS, k
        r[k[0]] = dict(sem="cs", klass=KLASS[k[1]], cel=chislo(k[2]))
    return r


def zag(hid):
    return json.loads((VAR / f"{hid}.json").read_text(encoding="utf-8"))


def ozhidanie(row, sid):
    """Набор правил S1 / S2: всё из AR01 плюс названное в строке — у обеих стратегий; у kvantil S1 `ili` заменён, S2 добавлен."""
    i = 0 if sid == "S1" else 1
    ro = {"sila": "z" if sid == "S1" else "polosa_doh", "okno": 20, "porog": 2.0, "maks": None, "stop": None, "cel": 0.5,
          "vyhod_vremya": None, "maks_signalov": 5, "otnositelno_indeksa": None, "otn_10": None}
    if sid == "S1":
        ro["ili"] = {"sila": "polosa_doh", "okno": 20, "porog": 2.0}
    ro["porog_storon"] = {"dlinnye": 2.5, "korotkie": 2.0}
    ro["zapret_korotkih"] = True
    ro["zapas_do_celi"] = 0.3
    sem = row["sem"]
    if sem == "ps":
        ro["porog_sigma"] = {"klass": row["klass"], "dlinnye": row["dl"], "korotkie": row["ko"]}
    elif sem == "kv":
        ro["ili"] = {"sila": "kvantil", "okno": 500, "porog_storon": {"dlinnye": row["ql"], "korotkie": row["qs"]}}
    else:
        ro["cel_sigma"] = {"klass": row["klass"], "cel": row["cel"]}
    return {"tf_signala": "10m", "tf_vhoda": "10m", "sessii": "osnovnaya", "napravleniya": "obe", "razryv_otkr": ro,
            "ves": {"mnozhitel": [2.6, 2.2][i], "posle": {"ishod": "ubytok", "dnej": 2, "koef": 0.5}},
            "trend": {"rezhim": "net"}, "vyhod": {"srednyaya": {"tip": "net"}, "atr_okno": 14, "pauza": 0},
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
    """Варианты кругов после 41-го — по спискам KARTOCHKA_N.json с N > 41."""
    return {h for f in VAR.glob("KARTOCHKA_*.json") if int(f.stem.split("_")[1]) > 41
            for h in json.loads(f.read_text(encoding="utf-8"))["varianty"]}


def test_tablicy_9_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = KARTA.read_text(encoding="utf-8")
    assert "Попытки № 1203–1220 (9 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 1203" in t and '"bez_luchshih_dnej": 3' in t
    assert [rows[h]["sem"] for h in IDS] == SEMID
    assert [(rows[h]["klass"], rows[h]["dl"], rows[h]["ko"]) for h in IDS[:3]] == [
        ("vysokaya", 2.25, 1.75), ("vysokaya", 2.5, 1.75), ("nizkaya", 3.0, 2.5)]
    assert [(rows[h]["ql"], rows[h]["qs"]) for h in IDS[3:6]] == [(0.99, 0.98), (0.995, 0.99), (0.985, 0.975)]
    assert [(rows[h]["klass"], rows[h]["cel"]) for h in IDS[6:]] == [("vysokaya", 0.75), ("vysokaya", 0.65), ("nizkaya", 0.35)]


@pytest.mark.parametrize("hid", IDS)
def test_as_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS)
def test_baza_ar01_vse_polya(hid):
    """Всё, что есть в AR01, есть в варианте (кроме `ili` S1 в AS04–AS06); отличие — одно поле по карточке."""
    j, ar = zag(hid), zag("AR01")
    assert set(j) == set(ar) and all(j[k] == ar[k] for k in set(ar) - SLUZH - {"S1", "S2"})
    novoe = {"ps": "porog_sigma", "cs": "cel_sigma", "kv": "ili"}[tablicy()[hid]["sem"]]
    for sid in ("S1", "S2"):
        ro, ro0 = j[sid]["razryv_otkr"], ar[sid]["razryv_otkr"]
        for k, v in ro0.items():
            if k != novoe:
                assert ro[k] == v, (hid, sid, k)
        assert set(ro) - set(ro0) <= {novoe} and novoe in ro
        for k in ("ves", "trend", "vyhod", "parametry", "tf_signala", "tf_vhoda", "sessii", "napravleniya"):
            assert j[sid][k] == ar[sid][k]
        assert ro["zapas_do_celi"] == 0.3 and ro["zapret_korotkih"] is True and ro["maks_signalov"] == 5
        assert ro["porog_storon"] == {"dlinnye": 2.5, "korotkie": 2.0}
        assert j[sid]["ves"]["mnozhitel"] == [2.6, 2.2][sid == "S2"] and "posle" in j[sid]["ves"]
    if tablicy()[hid]["sem"] == "kv":
        assert "ili" in ar["S1"]["razryv_otkr"] and "ili" not in ar["S2"]["razryv_otkr"]
        assert j["S1"]["razryv_otkr"]["ili"]["sila"] == j["S2"]["razryv_otkr"]["ili"]["sila"] == "kvantil"
    else:
        assert j["S1"]["razryv_otkr"]["ili"] == ar["S1"]["razryv_otkr"]["ili"]


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True and v.S1.sessii == v.S2.sessii == "osnovnaya"
    row = tablicy()[hid]
    for i, s in enumerate((v.S1, v.S2)):
        ro = s.razryv_otkr
        assert ro.zapret_korotkih is not None and ro.porog_storon is not None and ro.zapas_do_celi == 0.3 and ro.maks_signalov == 5
        assert s.ves.mnozhitel == [2.6, 2.2][i] and (s.ves.posle.ishod, s.ves.posle.dnej, s.ves.posle.koef) == ("ubytok", 2, 0.5)
        assert (ro.ili is not None) == (i == 0 or row["sem"] == "kv")      # у S2 `ili` — только `kvantil`, как в AR01
        if row["sem"] == "ps":
            assert (ro.porog_sigma.klass, ro.porog_sigma.dlinnye, ro.porog_sigma.korotkie) == (row["klass"], row["dl"], row["ko"])
        else:
            assert ro.porog_sigma is None
        if row["sem"] == "cs":
            assert (ro.cel_sigma.klass, ro.cel_sigma.cel) == (row["klass"], row["cel"])
        else:
            assert ro.cel_sigma is None
        assert ((ro.ili.sila if ro.ili else None) == "kvantil") == (row["sem"] == "kv")


def test_heshi_9_razlichny_i_otlichny_ot_baz():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 9, sorted(h.items())
    for baza in ("AJ03", "AK01", "AK12", "AL01", "AM01", "AP07", "AQ08", "AR01", "AR02", "AR09"):
        assert variant.hesh(variant.zagruzit(VAR / f"{baza}.json")) not in h.values()


def test_spisok_i_klyuchi_kartochki_kruga_41():
    k = json.loads((VAR / "KARTOCHKA_41.json").read_text(encoding="utf-8"))
    assert k == {"karta": 41, "varianty": IDS, "popytka_nachalo": 1203, "opredelenie": "s_dividendami", "shkala": "kalendarnaya",
                 "bez_luchshih_dnej": 3}
    assert sorted(p.stem for p in VAR.glob("AS[0-9][0-9].json")) == IDS
    assert not (set(IDS) & pozdnie_varianty())


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_41_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(418, 418 + len(nomera))) and len(nomera) >= 7
    for tema in ("porog_sigma", "kvantil", "cel_sigma", "zapas_do_celi", "zapret_korotkih", "porog_storon", "обеих стратегий", "mnozhitel",
                 "AR01", "`razryv_porog_sigma`", "`razryv_kvantil`", "`razryv_cel_sigma`", "`razryv_otkr`", "Р1–Р417", "1203", "K58",
                 "AJ03", "bez_luchshih_dnej", "заменяет", "0,01", "2,6", "2,2"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    ro = lambda sid, k, v: (lambda m: m[sid]["razryv_otkr"].__setitem__(k, v))
    ves = lambda sid, v: (lambda m: m[sid].__setitem__("ves", v))
    top = lambda k, v: (lambda m: m.__setitem__(k, v))
    pop = lambda sid, k: (lambda m: m[sid]["razryv_otkr"].pop(k))
    posle = {"ishod": "ubytok", "dnej": 2, "koef": 0.5}
    kv = lambda a, b, okno=500: {"sila": "kvantil", "okno": okno, "porog_storon": {"dlinnye": a, "korotkie": b}}
    ps = lambda k, a, b: {"klass": k, "dlinnye": a, "korotkie": b}
    cases = [
        ("AS01", ro("S1", "porog_sigma", ps("nizkaya", 2.25, 1.75)), ["S1"]), ("AS01", ro("S2", "porog_sigma", ps("vysokaya", 2.25, 2.0)), ["S2"]),
        ("AS01", pop("S2", "porog_sigma"), ["S2"]), ("AS01", ro("S1", "cel_sigma", {"klass": "vysokaya", "cel": 0.75}), ["S1"]),
        ("AS02", ro("S1", "porog_sigma", ps("vysokaya", 2.25, 1.75)), ["S1"]), ("AS02", ro("S2", "porog_sigma", ps("vysokaya", 2.5, 1.5)), ["S2"]),
        ("AS02", ro("S1", "porog_storon", {"dlinnye": 2.25, "korotkie": 1.75}), ["S1"]),
        ("AS03", ro("S2", "porog_sigma", ps("vysokaya", 3.0, 2.5)), ["S2"]), ("AS03", ro("S1", "porog_sigma", ps("nizkaya", 3.0, 2.0)), ["S1"]),
        ("AS03", ro("S2", "ili", kv(0.99, 0.98)), ["S2"]),
        ("AS04", ro("S1", "ili", kv(0.99, 0.98, 250)), ["S1"]), ("AS04", ro("S2", "ili", kv(0.98, 0.99)), ["S2"]),
        ("AS04", ro("S1", "ili", {"sila": "polosa_doh", "okno": 20, "porog": 2.0}), ["S1"]), ("AS04", pop("S2", "ili"), ["S2"]),
        ("AS05", ro("S2", "ili", kv(0.99, 0.99)), ["S2"]), ("AS05", ro("S1", "ili", kv(0.995, 0.98)), ["S1"]),
        ("AS05", ro("S1", "ili", {**kv(0.995, 0.99), "porog": 2.0}), ["S1"]),
        ("AS06", ro("S1", "ili", kv(0.985, 0.98)), ["S1"]), ("AS06", ro("S2", "ili", kv(0.975, 0.985)), ["S2"]),
        ("AS06", ro("S2", "ili", {"sila": "z", "okno": 500, "porog": 2.0}), ["S2"]),
        ("AS07", ro("S1", "cel_sigma", {"klass": "nizkaya", "cel": 0.75}), ["S1"]), ("AS07", ro("S2", "cel_sigma", {"klass": "vysokaya", "cel": 0.65}), ["S2"]),
        ("AS07", ro("S1", "cel", 0.75), ["S1"]),
        ("AS08", ro("S2", "cel_sigma", {"klass": "vysokaya", "cel": 0.75}), ["S2"]), ("AS08", pop("S1", "cel_sigma"), ["S1"]),
        ("AS09", ro("S1", "cel_sigma", {"klass": "vysokaya", "cel": 0.35}), ["S1"]), ("AS09", ro("S2", "cel_sigma", {"klass": "nizkaya", "cel": 0.45}), ["S2"]),
        ("AS09", ves("S2", {"mnozhitel": 2.2}), ["S2"]), ("AS09", ves("S1", {"mnozhitel": 2.5, "posle": posle}), ["S1"]),
        ("AS09", ro("S1", "ili", None), ["S1"]), ("AS09", ro("S2", "zapret_korotkih", False), ["S2"]),
        ("AS09", pop("S1", "zapas_do_celi"), ["S1"]), ("AS08", ro("S2", "maks_signalov", 7), ["S2"]),
        ("AS07", lambda m: m["S1"].__setitem__("napravleniya", "dlinnye"), ["S1"]),
        ("AS06", top("den", "fajl"), ["den"]), ("AS06", top("dividendy", False), ["dividendy"]),
        ("AS01", top("semejstvo", "razryv_kvantil"), ["semejstvo"]), ("AS04", top("semejstvo", "razryv_kvantil_x"), ["semejstvo"]),
        ("AS07", top("ogovorka", OGOV["kv"]), ["ogovorka"]), ("AS01", top("id", "AS02"), ["id"]),
        ("AS01", top("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    for a, b in (("AS01", "AS07"), ("AS02", "AS01"), ("AS04", "AS05"), ("AS07", "AS08"), ("AS08", "AS09"), ("AS03", "AS06")):
        assert sverit(a, zag(b), rows) != []
