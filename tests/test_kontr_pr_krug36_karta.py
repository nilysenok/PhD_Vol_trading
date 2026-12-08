"""K15-36, круг 36: 11 карточек `varianty/AN01.json … AN11.json` равны таблицам `KARTOCHKA_36.md`; все 11 читаются загрузчиком движка
(K53: `dolya_oborota`, `sila = atr | z_mad | polosa_mad`, `za_diapazon`, `ili.porog_storon`; K48: `zapret_korotkih`, `porog_storon`; K43: `ili`);
база = AJ03 плюс `zapret_korotkih` (= AK12 с `maks_signalov` 5), AN01–AN03 = AL01 плюс `dolya_oborota`; хэши различны; толкования Р382… записаны.
Ожидание строится из текста карточки (разбор четырёх таблиц), не из JSON кругов; AK12 / AL01 / AJ03 берутся из файлов только в тестах «база».
Счёта нет: только `variant.zagruzit`, `variant.hesh`. Мутанты: подмена поля, значения, стратегии, семейства — ловятся."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_36.md"
VAR = DOC / "varianty"
IDS = [f"AN{i:02d}" for i in range(1, 12)]
SEM = {"dob": "razryv_dolya_oborota", "atr": "razryv_atr", "mad": "razryv_mad", "zd": "razryv_za_diapazon"}
OGOV = {"dob": "вариант ограничения сделки долей оборота: см. оговорку KARTOCHKA_36",
        "atr": "вариант нормировки разрыва по ATR: см. оговорку KARTOCHKA_36",
        "mad": "вариант устойчивой σ по медианному отклонению: см. оговорку KARTOCHKA_36",
        "zd": "вариант «чистого» разрыва за вчерашний диапазон: см. оговорку KARTOCHKA_36"}
SLUZH = {"id", "opisanie", "semejstvo", "ogovorka"}
NOVYE = ("dolya_oborota", "za_diapazon")
BAZA_ILI = {"dlinnye": 2.5, "korotkie": 2.0}


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", "."))


def strok(blk, n):
    out = []
    for ln in blk.split("\n"):
        if re.match(r"^\| AN\d\d \|", ln):
            k = kletki(ln)
            assert len(k) == n, ln
            out.append(k)
    return out


def mad_s1(c):
    if c == "база":
        return None
    m = re.match(r"^`z_mad` (\d+) `ili` `polosa_doh`, пороги ([\d,]+) / ([\d,]+)$", c)
    assert m, c
    return dict(okno=int(m.group(1)), dl=chislo(m.group(2)), ko=chislo(m.group(3)))


def mad_s2(c):
    if c == "база":
        return None
    m = re.match(r"^`polosa_mad` (\d+), пороги ([\d,]+) / ([\d,]+)$", c)
    assert m, c
    return dict(okno=int(m.group(1)), dl=chislo(m.group(2)), ko=chislo(m.group(3)))


def tablicy():
    """{id: dict(sem, ...)} — из четырёх таблиц карточки."""
    t = KARTA.read_text(encoding="utf-8")
    a = t.split("### Ограничение долей оборота (семейство")[1].split("### Нормировка по ATR")[0]
    b = t.split("### Нормировка по ATR (семейство")[1].split("### Устойчивая σ")[0]
    c = t.split("### Устойчивая σ (семейство")[1].split("### «Чистый» разрыв")[0]
    d = t.split("### «Чистый» разрыв (семейство")[1].split("\nПороги `atr`")[0]
    assert "`atr` 14 `ili` `polosa_doh` 20" in b
    r = {}
    for k in strok(a, 3):
        r[k[0]] = dict(sem="dob", K=int(k[1]), q=chislo(k[2]))
    for k in strok(b, 3):
        r[k[0]] = dict(sem="atr", dl=chislo(k[1]), ko=chislo(k[2]))
    for k in strok(c, 3):
        r[k[0]] = dict(sem="mad", s1=mad_s1(k[1]), s2=mad_s2(k[2]))
    for k in strok(d, 2):
        m = re.match(r"^`(obe|dlinnye)`$", k[1])
        assert m, k
        r[k[0]] = dict(sem="zd", zd=m.group(1))
    return r


def zag(hid, papka=VAR):
    return json.loads((papka / f"{hid}.json").read_text(encoding="utf-8"))


def ozhidanie(row, sid):
    """Набор правил S1 / S2: база (AJ03 плюс `zapret_korotkih`) плюс названное в строке таблицы карточки."""
    ro = {"sila": "z" if sid == "S1" else "polosa_doh", "okno": 20, "porog": 2.0, "maks": None, "stop": None, "cel": 0.5,
          "vyhod_vremya": None, "maks_signalov": 5, "otnositelno_indeksa": None, "otn_10": None}
    if sid == "S1":
        ro["ili"] = {"sila": "polosa_doh", "okno": 20, "porog": 2.0}
    ro["porog_storon"] = dict(BAZA_ILI)
    ro["zapret_korotkih"] = True
    m = {"tf_signala": "10m", "tf_vhoda": "10m", "sessii": "osnovnaya", "napravleniya": "obe", "razryv_otkr": ro,
         "trend": {"rezhim": "net"}, "vyhod": {"srednyaya": {"tip": "net"}, "atr_okno": 14, "pauza": 0},
         "parametry": {"rezhim": "postoyannye"}}
    sem = row["sem"]
    if sem == "dob":
        ro["dolya_oborota"] = {"kapital_mln": row["K"], "dolya": row["q"]}
        m["ves"] = {"mnozhitel": 2.5 if sid == "S1" else 2.1}
    elif sem == "atr":
        if sid == "S1":
            ro.update(sila="atr", okno=14, porog_storon={"dlinnye": row["dl"], "korotkie": row["ko"]})
            ro["ili"]["porog_storon"] = dict(BAZA_ILI)
    elif sem == "mad":
        s = row["s1" if sid == "S1" else "s2"]
        if s is not None:
            ro.update(sila="z_mad" if sid == "S1" else "polosa_mad", okno=s["okno"], porog_storon={"dlinnye": s["dl"], "korotkie": s["ko"]})
            if sid == "S1":
                ro["ili"]["porog_storon"] = dict(BAZA_ILI)
    else:
        ro["za_diapazon"] = row["zd"]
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
    """Варианты кругов после 36-го — по спискам KARTOCHKA_N.json с N > 36."""
    return {h for f in VAR.glob("KARTOCHKA_*.json") if int(f.stem.split("_")[1]) > 36
            for h in json.loads(f.read_text(encoding="utf-8"))["varianty"]}


def bez_novyh(s):
    s = copy.deepcopy(s)
    for k in NOVYE + ("maks_signalov_storony", "cel_storon", "povtor", "vtoroj_den", "cel_posle", "oborot_rang", "mediana_maks"):
        s["razryv_otkr"].pop(k, None)
    s["razryv_otkr"]["maks_signalov"] = 5
    s.pop("ves", None)
    return s


def test_tablicy_11_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = KARTA.read_text(encoding="utf-8")
    assert "Попытки № 1109–1130 (11 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 1109" in t and '"bez_luchshih_dnej": 3' in t
    assert [rows[h]["sem"] for h in IDS] == ["dob"] * 3 + ["atr"] * 3 + ["mad"] * 3 + ["zd"] * 2
    assert [(rows[h]["K"], rows[h]["q"]) for h in IDS[:3]] == [(10, 0.25), (10, 0.1), (100, 0.25)]
    assert [(rows[h]["dl"], rows[h]["ko"]) for h in IDS[3:6]] == [(2.0, 1.5), (1.75, 1.25), (1.5, 1.25)]
    assert rows["AN07"]["s1"] == dict(okno=20, dl=2.5, ko=2.0) and rows["AN07"]["s2"] is None
    assert rows["AN08"]["s1"] == dict(okno=20, dl=3.0, ko=2.5) and rows["AN08"]["s2"] is None
    assert rows["AN09"]["s1"] is None and rows["AN09"]["s2"] == dict(okno=20, dl=2.5, ko=2.0)
    assert [rows[h]["zd"] for h in IDS[9:]] == ["obe", "dlinnye"]
    assert all(f"`{s}`" in t for s in SEM.values())


@pytest.mark.parametrize("hid", IDS)
def test_an_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS[:3])
def test_an01_03_ravny_al01_krome_dolya_oborota(hid):
    j, al01, row = zag(hid), zag("AL01"), tablicy()[hid]
    assert set(j) == set(al01) and all(j[k] == al01[k] for k in set(al01) - SLUZH - {"S1", "S2"})
    for sid in ("S1", "S2"):
        ro = copy.deepcopy(j[sid]["razryv_otkr"])
        assert ro.pop("dolya_oborota") == {"kapital_mln": row["K"], "dolya": row["q"]}
        assert ro == al01[sid]["razryv_otkr"]
        assert {k: v for k, v in j[sid].items() if k != "razryv_otkr"} == {k: v for k, v in al01[sid].items() if k != "razryv_otkr"}


@pytest.mark.parametrize("hid", IDS)
def test_baza_aj03_zapret_i_izmenenie_tolko_nazvannoe(hid):
    j, ak12, aj03 = zag(hid), zag("AK12"), zag("AJ03")
    row = tablicy()[hid]
    assert set(j) == set(ak12) and all(j[k] == ak12[k] for k in set(ak12) - SLUZH - {"S1", "S2"})
    for sid in ("S1", "S2"):
        ro = j[sid]["razryv_otkr"]
        assert ro["cel"] == 0.5 and ro["maks_signalov"] == 5 and ro["zapret_korotkih"] is True
        assert ("ves" in j[sid]) is (row["sem"] == "dob")
        assert ("dolya_oborota" in ro) is (row["sem"] == "dob")
        assert ("za_diapazon" in ro) is (row["sem"] == "zd")
        if row["sem"] in ("zd", "dob"):                                   # правила = AJ03 плюс zapret_korotkih
            ro3 = copy.deepcopy(aj03[sid]["razryv_otkr"])
            ro3["zapret_korotkih"] = True
            assert {k: v for k, v in ro.items() if k not in NOVYE} == ro3
            assert bez_novyh(j[sid]) == bez_novyh(ak12[sid])
    izm = {"atr": ("S1",), "mad": tuple(s for s, k in (("S1", "s1"), ("S2", "s2")) if row.get(k))}.get(row["sem"], ())
    for sid in ("S1", "S2"):                                              # неназванная стратегия — база AK12 с maks_signalov 5
        if sid not in izm and row["sem"] in ("atr", "mad"):
            assert bez_novyh(j[sid]) == bez_novyh(ak12[sid])


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True and v.S1.sessii == v.S2.sessii == "osnovnaya"
    i = IDS.index(hid)
    rows = tablicy()[hid]
    for sid, s in (("S1", v.S1), ("S2", v.S2)):
        ro = s.razryv_otkr
        assert ro.zapret_korotkih is not None and ro.porog_storon is not None
        assert ro.maks_signalov == 5 and ro.cel == 0.5 and ro.maks_signalov_storony is None
        assert (s.ves is not None) is (i < 3)
        assert (ro.dolya_oborota is not None) is (i < 3)
        assert (ro.za_diapazon is not None) is (i >= 9)
        assert ro.cel_storon is None and ro.povtor is None and ro.vtoroj_den is None and ro.cel_posle is None
        assert ro.oborot_rang is None and ro.mediana_maks is None
        if rows["sem"] == "dob":
            assert (ro.dolya_oborota.kapital_mln, ro.dolya_oborota.dolya) == (rows["K"], rows["q"])
        if rows["sem"] == "zd":
            assert ro.za_diapazon == rows["zd"]
        if rows["sem"] in ("atr", "mad"):
            q = rows["s1"] if rows["sem"] == "mad" and sid == "S1" else rows["s2"] if rows["sem"] == "mad" else None
            if rows["sem"] == "atr" and sid == "S1":
                assert ro.sila == "atr" and ro.okno == 14
                assert (ro.porog_storon.dlinnye, ro.porog_storon.korotkie) == (rows["dl"], rows["ko"])
            elif q is not None:
                assert ro.sila == ("z_mad" if sid == "S1" else "polosa_mad") and ro.okno == q["okno"]
                assert (ro.porog_storon.dlinnye, ro.porog_storon.korotkie) == (q["dl"], q["ko"])
            else:
                assert ro.sila == ("z" if sid == "S1" else "polosa_doh") and ro.okno == 20
                assert (ro.porog_storon.dlinnye, ro.porog_storon.korotkie) == (2.5, 2.0)
            if sid == "S1" and (rows["sem"] == "atr" or q is not None):
                assert (ro.ili.porog_storon.dlinnye, ro.ili.porog_storon.korotkie) == (2.5, 2.0) and ro.ili.sila == "polosa_doh"
            else:
                assert ro.ili is None or ro.ili.porog_storon is None
        else:
            assert sid == "S2" or ro.ili.porog_storon is None


def test_heshi_11_razlichny_i_otlichny_ot_baz():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 11, sorted(h.items())
    for baza in ("AJ03", "AK01", "AK12", "AL01", "AL06", "AM01"):
        assert variant.hesh(variant.zagruzit(VAR / f"{baza}.json")) not in h.values()


def test_spisok_i_klyuchi_kartochki_kruga_36():
    k = json.loads((VAR / "KARTOCHKA_36.json").read_text(encoding="utf-8"))
    assert k == {"karta": 36, "varianty": IDS, "popytka_nachalo": 1109, "opredelenie": "s_dividendami", "shkala": "kalendarnaya",
                 "bez_luchshih_dnej": 3}
    assert sorted(p.stem for p in VAR.glob("AN[0-9][0-9].json")) == IDS
    assert not (set(IDS) & pozdnie_varianty())


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_36_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(382, 382 + len(nomera))) and len(nomera) >= 7
    for tema in ("dolya_oborota", "atr", "z_mad", "polosa_mad", "za_diapazon", "ili.porog_storon", "zapret_korotkih", "porog_storon", "обеих стратегий",
                 "`razryv_dolya_oborota`", "`razryv_atr`", "`razryv_mad`", "`razryv_za_diapazon`",
                 "`razryv_otkr`", "Р1–Р381", "1109", "K53", "AK12", "AL01", "AJ03", "bez_luchshih_dnej", "porog", "ili", "2,5 / 2,0"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    s = lambda sid, k, v: (lambda m: m[sid]["razryv_otkr"].__setitem__(k, v))
    top = lambda k, v: (lambda m: m.__setitem__(k, v))
    pop = lambda sid, k: (lambda m: m[sid]["razryv_otkr"].pop(k))
    ves = lambda sid, v: (lambda m: m[sid].__setitem__("ves", v))
    ili_ps = lambda v: (lambda m: m["S1"]["razryv_otkr"]["ili"].__setitem__("porog_storon", v)) if v else \
        (lambda m: m["S1"]["razryv_otkr"]["ili"].pop("porog_storon"))
    napr = lambda sid, v: (lambda m: m[sid].__setitem__("napravleniya", v))
    cases = [
        ("AN01", s("S1", "dolya_oborota", {"kapital_mln": 10, "dolya": 0.1}), ["S1"]),
        ("AN01", s("S2", "dolya_oborota", {"kapital_mln": 100, "dolya": 0.25}), ["S2"]), ("AN01", pop("S2", "dolya_oborota"), ["S2"]),
        ("AN01", ves("S1", {"mnozhitel": 2.1}), ["S1"]), ("AN01", lambda m: m["S2"].pop("ves"), ["S2"]),
        ("AN02", s("S1", "dolya_oborota", {"kapital_mln": 10, "dolya": 0.25}), ["S1"]),
        ("AN02", s("S2", "dolya_oborota", {"kapital_mln": 1, "dolya": 0.1}), ["S2"]),
        ("AN03", s("S1", "dolya_oborota", {"kapital_mln": 10, "dolya": 0.25}), ["S1"]), ("AN03", ves("S2", {"mnozhitel": 2.5}), ["S2"]),
        ("AN04", s("S1", "porog_storon", {"dlinnye": 1.5, "korotkie": 2.0}), ["S1"]), ("AN04", ili_ps(None), ["S1"]),
        ("AN04", ili_ps({"dlinnye": 2.0, "korotkie": 1.5}), ["S1"]), ("AN04", s("S1", "sila", "z"), ["S1"]),
        ("AN04", s("S1", "okno", 20), ["S1"]), ("AN04", s("S2", "sila", "atr"), ["S2"]),
        ("AN05", s("S1", "porog_storon", {"dlinnye": 1.25, "korotkie": 1.75}), ["S1"]), ("AN05", s("S2", "za_diapazon", "obe"), ["S2"]),
        ("AN06", s("S1", "porog_storon", {"dlinnye": 1.5, "korotkie": 1.5}), ["S1"]), ("AN06", s("S1", "zapret_korotkih", False), ["S1"]),
        ("AN07", s("S1", "sila", "atr"), ["S1"]), ("AN07", s("S1", "porog_storon", {"dlinnye": 3.0, "korotkie": 2.5}), ["S1"]),
        ("AN07", s("S2", "sila", "polosa_mad"), ["S2"]), ("AN07", ili_ps(None), ["S1"]),
        ("AN08", s("S1", "porog_storon", {"dlinnye": 2.5, "korotkie": 2.0}), ["S1"]), ("AN08", s("S1", "sila", "z"), ["S1"]),
        ("AN08", ili_ps({"dlinnye": 3.0, "korotkie": 2.5}), ["S1"]),
        ("AN09", s("S2", "sila", "polosa_doh"), ["S2"]), ("AN09", s("S1", "sila", "z_mad"), ["S1"]),
        ("AN09", s("S2", "porog_storon", {"dlinnye": 2.0, "korotkie": 2.5}), ["S2"]), ("AN09", s("S2", "okno", 14), ["S2"]),
        ("AN10", s("S1", "za_diapazon", "dlinnye"), ["S1"]), ("AN10", pop("S2", "za_diapazon"), ["S2"]),
        ("AN11", s("S2", "za_diapazon", "obe"), ["S2"]), ("AN11", s("S1", "za_diapazon", None), ["S1"]),
        ("AN11", s("S1", "ili", None), ["S1"]), ("AN11", s("S2", "vyhod_vremya", "12:00"), ["S2"]),
        ("AN10", s("S1", "porog", 1.5), ["S1"]), ("AN10", s("S2", "maks_signalov", 7), ["S2"]),
        ("AN07", napr("S1", "dlinnye"), ["S1"]), ("AN10", napr("S2", "korotkie"), ["S2"]),
        ("AN06", top("den", "fajl"), ["den"]), ("AN06", top("dividendy", False), ["dividendy"]),
        ("AN01", top("semejstvo", "razryv_atr"), ["semejstvo"]), ("AN04", top("semejstvo", "razryv_mad"), ["semejstvo"]),
        ("AN07", top("semejstvo", "razryv_atr"), ["semejstvo"]), ("AN10", top("ogovorka", OGOV["dob"]), ["ogovorka"]),
        ("AN01", top("id", "AN02"), ["id"]), ("AN01", top("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    for a, b in (("AN01", "AN02"), ("AN04", "AN05"), ("AN07", "AN08"), ("AN10", "AN11"), ("AN08", "AN09")):
        assert sverit(a, zag(b), rows) != []
