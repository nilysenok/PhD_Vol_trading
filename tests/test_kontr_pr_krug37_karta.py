"""K15-37, круг 37: 9 карточек `varianty/AO01.json … AO09.json` равны таблицам `KARTOCHKA_37.md`; все 9 читаются загрузчиком движка
(K54: `razryv_otkr.porog_likvid`, блоки `polosa_chas`, `polosa_den`); база AO01–AO03 = AK12 с `maks_signalov` 5 плюс `porog_likvid`; хэши различны; толкования Р390… записаны.
Ожидание строится из текста карточки (разбор трёх таблиц), не из JSON кругов; AK12 берётся из файла только в тесте «база».
Счёта нет: только `variant.zagruzit`, `variant.hesh`. Мутанты: подмена поля, значения, стратегии, семейства — ловятся."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_37.md"
VAR = DOC / "varianty"
IDS = [f"AO{i:02d}" for i in range(1, 10)]
SEM = {"lik": "razryv_porog_likvid", "chas": "polosa_chas", "den": "polosa_den"}
OGOV = {"lik": "вариант порогов разрыва по ликвидности: см. оговорку KARTOCHKA_37",
        "chas": "вариант одиночного выхода за часовую полосу: см. оговорку KARTOCHKA_37",
        "den": "вариант одиночного выхода за дневную полосу: см. оговорку KARTOCHKA_37"}
SLUZH = {"id", "opisanie", "semejstvo", "ogovorka"}
BAZA_PS = {"dlinnye": 2.5, "korotkie": 2.0}


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", "."))


def strok(blk, n):
    out = []
    for ln in blk.split("\n"):
        if re.match(r"^\| AO\d\d \|", ln):
            k = kletki(ln)
            assert len(k) == n, ln
            out.append(k)
    return out


def tablicy():
    """{id: dict(sem, dl, ko)} — из трёх таблиц карточки (покупка → dl, продажа → ko)."""
    t = KARTA.read_text(encoding="utf-8")
    a = t.split("### Пороги по ликвидности (семейство")[1].split("### Одиночный выход за часовую")[0]
    b = t.split("### Одиночный выход за часовую полосу (семейство")[1].split("### Одиночный выход за дневную")[0]
    c = t.split("### Одиночный выход за дневную полосу (семейство")[1].split("\nФайлы —")[0]
    assert "S1 — `z`, S2 — `polosa`; `okno` 40 часовых баров; `cel` 0,5; `maks_signalov` 2" in b
    assert "`okno` 20; `maks_signalov` 2; `dnej` 5; `cel` 0,5 (S1)" in c
    r = {}
    for k in strok(a, 3):
        r[k[0]] = dict(sem="lik", dl=chislo(k[1]), ko=chislo(k[2]))
    for k in strok(b, 2):
        r[k[0]] = dict(sem="chas", dl=chislo(k[1]), ko=chislo(k[1]))
    for k in strok(c, 3):
        r[k[0]] = dict(sem="den", dl=chislo(k[1]), ko=chislo(k[2]))
    return r


def zag(hid, papka=VAR):
    return json.loads((papka / f"{hid}.json").read_text(encoding="utf-8"))


def ozhidanie(row, sid):
    """Набор правил S1 / S2 из строки таблицы карточки."""
    m = {"tf_signala": "10m", "tf_vhoda": "10m", "sessii": "osnovnaya", "napravleniya": "obe"}
    ps = {"dlinnye": row["dl"], "korotkie": row["ko"]}
    if row["sem"] == "lik":
        ro = {"sila": "z" if sid == "S1" else "polosa_doh", "okno": 20, "porog": 2.0, "maks": None, "stop": None, "cel": 0.5,
              "vyhod_vremya": None, "maks_signalov": 5, "otnositelno_indeksa": None, "otn_10": None}
        if sid == "S1":
            ro["ili"] = {"sila": "polosa_doh", "okno": 20, "porog": 2.0}
        ro.update(porog_storon=dict(BAZA_PS), zapret_korotkih=True, porog_likvid={"okno": 60, "luchshie": 8, **ps})
        m["razryv_otkr"] = ro
    elif row["sem"] == "chas":
        m["polosa_chas"] = {"sila": "z" if sid == "S1" else "polosa", "okno": 40, "porog_storon": ps, "cel": 0.5, "s": "10:00",
                            "po": "16:00", "maks_signalov": 2, "zapret_korotkih": True}
    else:
        m["polosa_den"] = {"sila": "z" if sid == "S1" else "polosa", "okno": 20, "porog_storon": ps, "dnej": 5,
                           "cel": 0.5 if sid == "S1" else None, "maks_signalov": 2, "zapret_korotkih": True}
    m.update(trend={"rezhim": "net"}, vyhod={"srednyaya": {"tip": "net"}, "atr_okno": 14, "pauza": 0}, parametry={"rezhim": "postoyannye"})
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
    """Варианты кругов после 37-го — по спискам KARTOCHKA_N.json с N > 37."""
    return {h for f in VAR.glob("KARTOCHKA_*.json") if int(f.stem.split("_")[1]) > 37
            for h in json.loads(f.read_text(encoding="utf-8"))["varianty"]}


def test_tablicy_9_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = KARTA.read_text(encoding="utf-8")
    assert "Попытки № 1131–1148 (9 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 1131" in t and '"bez_luchshih_dnej": 3' in t
    assert [rows[h]["sem"] for h in IDS] == ["lik"] * 3 + ["chas"] * 3 + ["den"] * 3
    assert [(rows[h]["dl"], rows[h]["ko"]) for h in IDS] == [(2.0, 1.75), (2.0, 1.5), (1.5, 1.5), (2.5, 2.5), (3.0, 3.0), (3.5, 3.5),
                                                              (2.0, 2.0), (2.5, 2.5), (2.5, 2.0)]
    assert all(f"`{s}`" in t for s in ("razryv_porog_likvid", "polosa_chas", "polosa_den"))


@pytest.mark.parametrize("hid", IDS)
def test_ao_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS[:3])
def test_baza_ak12_i_izmenenie_tolko_porog_likvid(hid):
    j, ak12 = zag(hid), zag("AK12")
    assert set(j) == set(ak12) and all(j[k] == ak12[k] for k in set(ak12) - SLUZH - {"S1", "S2"})
    for sid in ("S1", "S2"):
        ro = copy.deepcopy(j[sid]["razryv_otkr"])
        ro.pop("porog_likvid")
        ro0 = copy.deepcopy(ak12[sid]["razryv_otkr"])
        ro0["maks_signalov"] = 5
        assert ro == ro0 and "ves" not in j[sid] and "porog_storon" not in ro.get("ili", {})
        assert {k: v for k, v in j[sid].items() if k != "razryv_otkr"} == {k: v for k, v in ak12[sid].items() if k != "razryv_otkr"}


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True and v.S1.sessii == v.S2.sessii == "osnovnaya"
    row, i = tablicy()[hid], IDS.index(hid)
    for sid, s in (("S1", v.S1), ("S2", v.S2)):
        assert s.ves is None
        if i < 3:
            lk = s.razryv_otkr.porog_likvid
            assert (lk.okno, lk.luchshie, lk.dlinnye, lk.korotkie) == (60, 8, row["dl"], row["ko"])
            assert s.polosa_chas is None and s.polosa_den is None
            assert s.razryv_otkr.maks_signalov == 5 and s.razryv_otkr.zapret_korotkih is not None
            assert s.razryv_otkr.porog_storon is not None and (s.razryv_otkr.ili is None or s.razryv_otkr.ili.porog_storon is None)
            continue
        b = s.polosa_chas if i < 6 else s.polosa_den
        assert (s.polosa_den if i < 6 else s.polosa_chas) is None and s.razryv_otkr is None
        assert b.sila == ("z" if sid == "S1" else "polosa") and b.maks_signalov == 2 and b.zapret_korotkih is not None
        assert (b.porog_storon.dlinnye, b.porog_storon.korotkie) == (row["dl"], row["ko"])
        if i < 6:
            assert (b.okno, b.cel, b.s, b.po) == (40, 0.5, "10:00", "16:00")
        else:
            assert (b.okno, b.dnej) == (20, 5) and b.cel == (0.5 if sid == "S1" else None)


def test_heshi_9_razlichny_i_otlichny_ot_baz():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 9, sorted(h.items())
    for baza in ("AJ03", "AK01", "AK12", "AL01", "AN01", "AH01"):
        assert variant.hesh(variant.zagruzit(VAR / f"{baza}.json")) not in h.values()


def test_spisok_i_klyuchi_kartochki_kruga_37():
    k = json.loads((VAR / "KARTOCHKA_37.json").read_text(encoding="utf-8"))
    assert k == {"karta": 37, "varianty": IDS, "popytka_nachalo": 1131, "opredelenie": "s_dividendami", "shkala": "kalendarnaya",
                 "bez_luchshih_dnej": 3}
    assert sorted(p.stem for p in VAR.glob("AO[0-9][0-9].json")) == IDS
    assert not (set(IDS) & pozdnie_varianty())


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_37_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(390, 390 + len(nomera))) and len(nomera) >= 7
    for tema in ("porog_likvid", "polosa_chas", "polosa_den", "zapret_korotkih", "porog_storon", "cel = null", "ili.porog_storon",
                 "`razryv_porog_likvid`", "`razryv_otkr`", "Р1–Р389", "1131", "K54", "AK12", "AJ03", "bez_luchshih_dnej", "dlinnye", "korotkie"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    blk = lambda sid, b, k, v: (lambda m: m[sid][b].__setitem__(k, v))
    ps = lambda sid, b, dl, ko: blk(sid, b, "porog_storon", {"dlinnye": dl, "korotkie": ko})
    top = lambda k, v: (lambda m: m.__setitem__(k, v))
    cases = [
        ("AO01", blk("S1", "razryv_otkr", "porog_likvid", {"okno": 60, "luchshie": 8, "dlinnye": 1.75, "korotkie": 2.0}), ["S1"]),
        ("AO01", blk("S2", "razryv_otkr", "porog_likvid", {"okno": 60, "luchshie": 10, "dlinnye": 2.0, "korotkie": 1.75}), ["S2"]),
        ("AO01", blk("S1", "razryv_otkr", "porog_likvid", {"okno": 20, "luchshie": 8, "dlinnye": 2.0, "korotkie": 1.75}), ["S1"]),
        ("AO01", lambda m: m["S2"]["razryv_otkr"].pop("porog_likvid"), ["S2"]),
        ("AO01", blk("S1", "razryv_otkr", "maks_signalov", 7), ["S1"]),
        ("AO01", blk("S2", "razryv_otkr", "zapret_korotkih", False), ["S2"]),
        ("AO02", ps("S1", "razryv_otkr", 2.0, 1.5), ["S1"]),
        ("AO02", lambda m: m["S1"]["razryv_otkr"]["ili"].__setitem__("porog_storon", dict(BAZA_PS)), ["S1"]),
        ("AO03", blk("S2", "razryv_otkr", "porog_likvid", {"okno": 60, "luchshie": 8, "dlinnye": 1.5, "korotkie": 2.0}), ["S2"]),
        ("AO03", lambda m: m["S1"].__setitem__("ves", {"mnozhitel": 2.5}), ["S1"]),
        ("AO04", ps("S1", "polosa_chas", 3.0, 3.0), ["S1"]), ("AO04", ps("S2", "polosa_chas", 2.5, 3.0), ["S2"]),
        ("AO04", blk("S1", "polosa_chas", "sila", "polosa"), ["S1"]), ("AO04", blk("S2", "polosa_chas", "sila", "z"), ["S2"]),
        ("AO04", blk("S1", "polosa_chas", "okno", 20), ["S1"]), ("AO04", blk("S2", "polosa_chas", "cel", 1.0), ["S2"]),
        ("AO05", blk("S1", "polosa_chas", "maks_signalov", 1), ["S1"]), ("AO05", blk("S2", "polosa_chas", "zapret_korotkih", None), ["S2"]),
        ("AO05", blk("S1", "polosa_chas", "po", "17:00"), ["S1"]), ("AO05", blk("S2", "polosa_chas", "s", "11:00"), ["S2"]),
        ("AO06", ps("S2", "polosa_chas", 3.5, 3.0), ["S2"]),
        ("AO07", blk("S1", "polosa_den", "dnej", 3), ["S1"]), ("AO07", blk("S2", "polosa_den", "cel", 0.5), ["S2"]),
        ("AO07", blk("S1", "polosa_den", "cel", None), ["S1"]), ("AO07", blk("S2", "polosa_den", "okno", 40), ["S2"]),
        ("AO08", ps("S1", "polosa_den", 2.5, 2.0), ["S1"]), ("AO08", blk("S2", "polosa_den", "maks_signalov", 3), ["S2"]),
        ("AO09", ps("S1", "polosa_den", 2.0, 2.5), ["S1"]), ("AO09", ps("S2", "polosa_den", 2.5, 2.5), ["S2"]),
        ("AO09", blk("S1", "polosa_den", "sila", "polosa"), ["S1"]), ("AO09", blk("S2", "polosa_den", "zapret_korotkih", False), ["S2"]),
        ("AO07", lambda m: m["S1"].__setitem__("napravleniya", "dlinnye"), ["S1"]),
        ("AO04", lambda m: m["S2"].__setitem__("napravleniya", "korotkie"), ["S2"]),
        ("AO06", top("den", "fajl"), ["den"]), ("AO06", top("dividendy", False), ["dividendy"]),
        ("AO01", top("semejstvo", "polosa_den"), ["semejstvo"]), ("AO04", top("semejstvo", "razryv_porog_likvid"), ["semejstvo"]),
        ("AO07", top("ogovorka", OGOV["chas"]), ["ogovorka"]), ("AO01", top("id", "AO02"), ["id"]), ("AO01", top("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    for a, b in (("AO01", "AO02"), ("AO04", "AO05"), ("AO07", "AO08"), ("AO08", "AO09"), ("AO03", "AO04")):
        assert sverit(a, zag(b), rows) != []
