"""K15-38, круг 38: 9 карточек `varianty/AP01.json … AP09.json` равны таблицам `KARTOCHKA_38.md`; все 9 читаются загрузчиком движка
(K55: `rynok_bar1`, `pered`, `zapas_do_celi`; K48: `zapret_korotkih`, `porog_storon`; K43: `ili`);
база = AJ03 плюс `zapret_korotkih` (= AK12 с `maks_signalov` 5, без веса), новое поле — у обеих стратегий одинаково; хэши различны; толкования Р397… записаны.
Ожидание строится из текста карточки (разбор трёх таблиц), не из JSON кругов; AK12 / AJ03 берутся из файлов только в тестах «база».
Счёта нет: только `variant.zagruzit`, `variant.hesh`. Мутанты: подмена поля, значения, стратегии, семейства — ловятся."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_38.md"
VAR = DOC / "varianty"
IDS = [f"AP{i:02d}" for i in range(1, 10)]
SEM = {"rb": "razryv_rynok_bar1", "pe": "razryv_pered", "za": "razryv_zapas"}
OGOV = {"rb": "вариант отбора по первому бару рынка: см. оговорку KARTOCHKA_38",
        "pe": "вариант отбора по предшествующему движению бумаги: см. оговорку KARTOCHKA_38",
        "za": "вариант отбора по запасу до цели: см. оговорку KARTOCHKA_38"}
SLUZH = {"id", "opisanie", "semejstvo", "ogovorka"}
NOVYE = ("rynok_bar1", "pered", "zapas_do_celi")
POLE = {"rb": "rynok_bar1", "pe": "pered", "za": "zapas_do_celi"}


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", "."))


def strok(blk):
    return [kletki(ln) for ln in blk.split("\n") if re.match(r"^\| AP\d\d \|", ln)]


def pered_iz(c):
    m = re.match(r"^`dvizhenie`, (\d+) дней, `(po|protiv)`, порог ([\d,]+)$", c)
    if m:
        return {"vid": "dvizhenie", "dnej": int(m.group(1)), "znak": m.group(2), "porog": chislo(m.group(3))}
    m = re.match(r"^`seriya`, (\d+) дня$", c)
    assert m, c
    return {"vid": "seriya", "dnej": int(m.group(1))}


def tablicy():
    """{id: dict(sem, znach)} — из трёх таблиц карточки."""
    t = KARTA.read_text(encoding="utf-8")
    a = t.split("### Первый бар рынка (семейство")[1].split("### Предшествующее движение")[0]
    b = t.split("### Предшествующее движение (семейство")[1].split("### Запас до цели")[0]
    c = t.split("### Запас до цели (семейство")[1].split("\nФайлы —")[0]
    r = {}
    for k in strok(a):
        m = re.match(r"^`(protiv|po|otn_protiv)`$", k[1])
        assert m and len(k) == 2, k
        r[k[0]] = dict(sem="rb", znach=m.group(1))
    for k in strok(b):
        assert len(k) == 2, k
        r[k[0]] = dict(sem="pe", znach=pered_iz(k[1]))
    for k in strok(c):
        assert len(k) == 2, k
        r[k[0]] = dict(sem="za", znach=chislo(k[1]))
    return r


def zag(hid):
    return json.loads((VAR / f"{hid}.json").read_text(encoding="utf-8"))


def ozhidanie(row, sid):
    """Набор правил S1 / S2: база (AJ03 плюс `zapret_korotkih`) плюс названное в строке таблицы карточки — у обеих стратегий."""
    ro = {"sila": "z" if sid == "S1" else "polosa_doh", "okno": 20, "porog": 2.0, "maks": None, "stop": None, "cel": 0.5,
          "vyhod_vremya": None, "maks_signalov": 5, "otnositelno_indeksa": None, "otn_10": None}
    if sid == "S1":
        ro["ili"] = {"sila": "polosa_doh", "okno": 20, "porog": 2.0}
    ro["porog_storon"] = {"dlinnye": 2.5, "korotkie": 2.0}
    ro["zapret_korotkih"] = True
    ro[POLE[row["sem"]]] = copy.deepcopy(row["znach"])
    return {"tf_signala": "10m", "tf_vhoda": "10m", "sessii": "osnovnaya", "napravleniya": "obe", "razryv_otkr": ro,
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
    """Варианты кругов после 38-го — по спискам KARTOCHKA_N.json с N > 38."""
    return {h for f in VAR.glob("KARTOCHKA_*.json") if int(f.stem.split("_")[1]) > 38
            for h in json.loads(f.read_text(encoding="utf-8"))["varianty"]}


def bez_novyh(s):
    s = copy.deepcopy(s)
    for k in NOVYE:
        s["razryv_otkr"].pop(k, None)
    s["razryv_otkr"]["maks_signalov"] = 5
    s.pop("ves", None)
    return s


def test_tablicy_9_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = KARTA.read_text(encoding="utf-8")
    assert "Попытки № 1149–1166 (9 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 1149" in t and '"bez_luchshih_dnej": 3' in t
    assert [rows[h]["sem"] for h in IDS] == ["rb"] * 3 + ["pe"] * 3 + ["za"] * 3
    assert [rows[h]["znach"] for h in IDS[:3]] == ["protiv", "po", "otn_protiv"]
    assert rows["AP04"]["znach"] == {"vid": "dvizhenie", "dnej": 5, "znak": "po", "porog": 0.5}
    assert rows["AP05"]["znach"] == {"vid": "dvizhenie", "dnej": 5, "znak": "protiv", "porog": 0.5}
    assert rows["AP06"]["znach"] == {"vid": "seriya", "dnej": 2}
    assert [rows[h]["znach"] for h in IDS[6:]] == [0.3, 0.5, 0.75]
    assert all(f"`{s}`" in t for s in SEM.values()) or "razryv_rynok_bar1" in t


@pytest.mark.parametrize("hid", IDS)
def test_ap_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS)
def test_baza_aj03_zapret_i_izmenenie_tolko_nazvannoe(hid):
    j, ak12, aj03 = zag(hid), zag("AK12"), zag("AJ03")
    row = tablicy()[hid]
    assert set(j) == set(ak12) and all(j[k] == ak12[k] for k in set(ak12) - SLUZH - {"S1", "S2"})
    for sid in ("S1", "S2"):
        ro = j[sid]["razryv_otkr"]
        assert ro["cel"] == 0.5 and ro["maks_signalov"] == 5 and ro["zapret_korotkih"] is True
        assert "ves" not in j[sid]
        assert [k for k in NOVYE if k in ro] == [POLE[row["sem"]]]
        ro3 = copy.deepcopy(aj03[sid]["razryv_otkr"])
        ro3["zapret_korotkih"] = True
        assert {k: v for k, v in ro.items() if k not in NOVYE} == ro3
        assert bez_novyh(j[sid]) == bez_novyh(ak12[sid])


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True and v.S1.sessii == v.S2.sessii == "osnovnaya"
    row = tablicy()[hid]
    for s in (v.S1, v.S2):
        ro = s.razryv_otkr
        assert ro.zapret_korotkih is not None and ro.porog_storon is not None and s.ves is None
        assert ro.maks_signalov == 5 and ro.cel == 0.5
        assert [k for k in NOVYE if getattr(ro, k) is not None] == [POLE[row["sem"]]]
        if row["sem"] == "rb":
            assert ro.rynok_bar1 == row["znach"]
        elif row["sem"] == "za":
            assert ro.zapas_do_celi == row["znach"]
        else:
            assert ro.pered is not None


def test_heshi_9_razlichny_i_otlichny_ot_baz():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 9, sorted(h.items())
    for baza in ("AJ03", "AK01", "AK12", "AL01", "AL06", "AM01", "AN04", "AO01"):
        assert variant.hesh(variant.zagruzit(VAR / f"{baza}.json")) not in h.values()


def test_spisok_i_klyuchi_kartochki_kruga_38():
    k = json.loads((VAR / "KARTOCHKA_38.json").read_text(encoding="utf-8"))
    assert k == {"karta": 38, "varianty": IDS, "popytka_nachalo": 1149, "opredelenie": "s_dividendami", "shkala": "kalendarnaya",
                 "bez_luchshih_dnej": 3}
    assert sorted(p.stem for p in VAR.glob("AP[0-9][0-9].json")) == IDS
    assert not (set(IDS) & pozdnie_varianty())


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_38_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(397, 397 + len(nomera))) and len(nomera) >= 7
    for tema in ("rynok_bar1", "pered", "zapas_do_celi", "zapret_korotkih", "porog_storon", "обеих стратегий", "M1",
                 "`razryv_rynok_bar1`", "`razryv_pered`", "`razryv_zapas`", "`razryv_otkr`", "Р1–Р396", "1149", "K55",
                 "AK12", "AL01", "AJ03", "bez_luchshih_dnej", "1–2 сделки", "2,5", "2,0"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    s = lambda sid, k, v: (lambda m: m[sid]["razryv_otkr"].__setitem__(k, v))
    top = lambda k, v: (lambda m: m.__setitem__(k, v))
    pop = lambda sid, k: (lambda m: m[sid]["razryv_otkr"].pop(k))
    cases = [
        ("AP01", s("S1", "rynok_bar1", "po"), ["S1"]), ("AP01", s("S2", "rynok_bar1", "otn_protiv"), ["S2"]),
        ("AP01", pop("S2", "rynok_bar1"), ["S2"]), ("AP02", pop("S1", "rynok_bar1"), ["S1"]),
        ("AP03", s("S1", "rynok_bar1", "protiv"), ["S1"]), ("AP03", s("S2", "zapas_do_celi", 0.3), ["S2"]),
        ("AP04", s("S1", "pered", {"vid": "dvizhenie", "dnej": 5, "znak": "protiv", "porog": 0.5}), ["S1"]),
        ("AP04", s("S2", "pered", {"vid": "dvizhenie", "dnej": 3, "znak": "po", "porog": 0.5}), ["S2"]),
        ("AP04", s("S1", "pered", {"vid": "dvizhenie", "dnej": 5, "znak": "po", "porog": 1.0}), ["S1"]),
        ("AP05", s("S2", "pered", {"vid": "dvizhenie", "dnej": 5, "znak": "po", "porog": 0.5}), ["S2"]),
        ("AP05", s("S1", "pered", {"vid": "seriya", "dnej": 2}), ["S1"]),
        ("AP06", s("S1", "pered", {"vid": "seriya", "dnej": 3}), ["S1"]),
        ("AP06", s("S2", "pered", {"vid": "seriya", "dnej": 2, "znak": "po", "porog": 0.5}), ["S2"]),
        ("AP07", s("S1", "zapas_do_celi", 0.5), ["S1"]), ("AP07", s("S2", "zapas_do_celi", 0.03), ["S2"]),
        ("AP08", s("S1", "zapas_do_celi", 0.75), ["S1"]), ("AP08", pop("S2", "zapas_do_celi"), ["S2"]),
        ("AP09", s("S2", "zapas_do_celi", 0.3), ["S2"]), ("AP09", s("S1", "rynok_bar1", "po"), ["S1"]),
        ("AP09", s("S1", "ili", None), ["S1"]), ("AP09", s("S2", "zapret_korotkih", False), ["S2"]),
        ("AP09", s("S1", "porog_storon", {"dlinnye": 2.0, "korotkie": 2.0}), ["S1"]), ("AP08", s("S2", "cel", 0.75), ["S2"]),
        ("AP08", s("S1", "maks_signalov", 7), ["S1"]), ("AP07", lambda m: m["S2"].__setitem__("ves", {"mnozhitel": 2.1}), ["S2"]),
        ("AP07", lambda m: m["S1"].__setitem__("napravleniya", "dlinnye"), ["S1"]),
        ("AP06", top("den", "fajl"), ["den"]), ("AP06", top("dividendy", False), ["dividendy"]),
        ("AP01", top("semejstvo", "razryv_pered"), ["semejstvo"]), ("AP04", top("semejstvo", "razryv_zapas"), ["semejstvo"]),
        ("AP07", top("ogovorka", OGOV["rb"]), ["ogovorka"]), ("AP01", top("id", "AP02"), ["id"]),
        ("AP01", top("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    for a, b in (("AP01", "AP02"), ("AP04", "AP05"), ("AP07", "AP08"), ("AP08", "AP09"), ("AP03", "AP06")):
        assert sverit(a, zag(b), rows) != []
