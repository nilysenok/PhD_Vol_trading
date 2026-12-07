"""K15-29, круг 29: 12 карточек `varianty/AG01.json … AG12.json` равны таблицам `KARTOCHKA_29.md`; все 12 читаются загрузчиком движка
(K44: `obem_otkr`, `vchera`, `vchera_sigma`; K39: `ves`); AG01–AG10 отличаются от AF05 только полями отбора (и `id`, `opisanie`,
`semejstvo`, `ogovorka`); AG11 / AG12 — только `ves`; хэши различны; толкования Р324… записаны.
Ожидание строится из текста карточки (разбор трёх таблиц), не из JSON кругов; AF05 берётся из файла только в тестах «отличается от».
Счёта нет: только `variant.zagruzit`, `variant.hesh`. Мутанты: подмена поля отбора, его значения, стратегии, веса, семейства — ловятся."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_29.md"
VAR = DOC / "varianty"
IDS = [f"AG{i:02d}" for i in range(1, 13)]
SEM = {"obem": "razryv_obem", "vchera": "razryv_vchera", "ves": "razryv_otkr_ves"}
OGOV = {"obem": "вариант отбора по объёму первого бара: см. оговорку KARTOCHKA_29",
        "vchera": "вариант отбора по вчерашнему дню: см. оговорку KARTOCHKA_29",
        "ves": "вариант одиночного разрыва с весом: см. оговорку KARTOCHKA_29"}
SLUZH = {"id", "opisanie", "semejstvo", "ogovorka"}


def tekst():
    return KARTA.read_text(encoding="utf-8")


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", "."))


def uslovie(s, okno):
    """Поля отбора из ячейки «условие» → dict полей razryv_otkr."""
    r = {}
    m = re.search(r"`vchera` = `(po|protiv)`", s)
    if m:
        r["vchera"] = m.group(1)
    m = re.search(r"`vchera_sigma` `(maks|min)` ([\d,]+)", s)
    if m:
        r["vchera_sigma"] = {m.group(1): chislo(m.group(2))}
    elif not m:
        m = re.match(r"`(maks|min)` ([\d,]+)", s)
        if m:
            r["obem_otkr"] = {"okno": okno, m.group(1): chislo(m.group(2))}
    return r


def tablicy():
    """{id: dict(sem, pole | ves1, ves2)} — из трёх таблиц карточки."""
    t = tekst()
    okno = int(re.search(r"семейство `razryv_obem`\), `okno` (\d+)", t).group(1))
    a = t.split("### Объём первого бара")[1].split("### Вчерашний день")[0]
    b = t.split("### Вчерашний день")[1].split("### Вес у обеих")[0]
    c = t.split("### Вес у обеих")[1].split("\nФайлы — ")[0]
    r = {}
    for sem, blk in (("obem", a), ("vchera", b), ("ves", c)):
        for ln in blk.split("\n"):
            if re.match(r"^\| AG\d\d \|", ln):
                k = kletki(ln)
                assert len(k) == (3 if sem == "ves" else 2) and k[0] not in r, ln
                if sem == "ves":
                    r[k[0]] = dict(sem=sem, v1=chislo(k[1]), v2=chislo(k[2]))
                else:
                    r[k[0]] = dict(sem=sem, pole=uslovie(k[1], okno))
    return r


def zag(hid, papka=VAR):
    return json.loads((papka / f"{hid}.json").read_text(encoding="utf-8"))


def baza(sila):
    ro = {"sila": sila, "okno": 20, "porog": 2.0, "maks": None, "stop": None, "cel": 0.5, "vyhod_vremya": None,
          "maks_signalov": 5, "otnositelno_indeksa": None, "otn_10": None}
    return {"tf_signala": "10m", "tf_vhoda": "10m", "sessii": "osnovnaya", "napravleniya": "obe", "razryv_otkr": ro,
            "trend": {"rezhim": "net"}, "vyhod": {"srednyaya": {"tip": "net"}, "atr_okno": 14, "pauza": 0},
            "parametry": {"rezhim": "postoyannye"}}


def ozhidanie(row, sid):
    """Набор правил S1 или S2 по строке таблицы карточки и общим условиям (S1 как AC01, S2 как AF05)."""
    m = baza("z" if sid == "S1" else "polosa_doh")
    if row["sem"] == "ves":
        m["ves"] = {"mnozhitel": row["v1"] if sid == "S1" else row["v2"]}
    else:
        m["razryv_otkr"].update(copy.deepcopy(row["pole"]))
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
    """Варианты кругов после 29-го — по спискам KARTOCHKA_N.json с N > 29."""
    return {h for f in VAR.glob("KARTOCHKA_*.json") if int(f.stem.split("_")[1]) > 29
            for h in json.loads(f.read_text(encoding="utf-8"))["varianty"]}


def test_tablicy_12_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = tekst()
    assert "Попытки № 945–968 (12 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 945" in t and '"bez_luchshih_dnej": 3' in t
    assert [rows[h]["sem"] for h in IDS] == ["obem"] * 4 + ["vchera"] * 6 + ["ves"] * 2
    assert [rows[h]["pole"] for h in IDS[:4]] == [{"obem_otkr": {"okno": 20, "maks": 1.0}}, {"obem_otkr": {"okno": 20, "maks": 1.5}},
                                                  {"obem_otkr": {"okno": 20, "maks": 2.5}}, {"obem_otkr": {"okno": 20, "min": 1.5}}]
    assert [rows[h]["pole"] for h in IDS[4:10]] == [
        {"vchera": "po"}, {"vchera": "protiv"}, {"vchera_sigma": {"maks": 1.0}}, {"vchera_sigma": {"min": 1.0}},
        {"vchera": "po", "vchera_sigma": {"min": 1.0}}, {"vchera": "protiv", "vchera_sigma": {"min": 1.0}}]
    assert [(rows[h]["v1"], rows[h]["v2"]) for h in IDS[10:]] == [(2.0, 1.6), (2.0, 2.0)]
    assert all(f"`{s}`" in t for s in SEM.values())


@pytest.mark.parametrize("hid", IDS)
def test_ag_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


def bez_otbora(s):
    s = copy.deepcopy(s)
    for k in ("obem_otkr", "vchera", "vchera_sigma"):
        s["razryv_otkr"].pop(k, None)
    s.pop("ves", None)
    return s


@pytest.mark.parametrize("hid", IDS[:10])
def test_ag01_ag10_otlichayutsya_ot_af05_tolko_otborom(hid):
    j, af = zag(hid), zag("AF05")
    assert set(j) == set(af) and all(j[k] == af[k] for k in set(af) - SLUZH - {"S1", "S2"})
    pole = tablicy()[hid]["pole"]
    for sid in ("S1", "S2"):
        assert bez_otbora(j[sid]) == af[sid]                                   # прочее — поле в поле как AF05
        ro = j[sid]["razryv_otkr"]
        assert {k: ro[k] for k in ("obem_otkr", "vchera", "vchera_sigma") if k in ro} == pole   # отбор обеим одинаково
        assert "ves" not in j[sid]


@pytest.mark.parametrize("hid", IDS[10:])
def test_ag11_ag12_otlichayutsya_ot_af05_tolko_vesom(hid):
    j, af = zag(hid), zag("AF05")
    for sid in ("S1", "S2"):
        assert set(j[sid]) - set(af[sid]) == {"ves"}
        assert bez_otbora(j[sid]) == af[sid] and j[sid]["razryv_otkr"] == af[sid]["razryv_otkr"]
    assert (j["S1"]["ves"], j["S2"]["ves"]) == ({"mnozhitel": 2.0}, {"mnozhitel": 1.6 if hid == "AG11" else 2.0})
    assert j["S1"]["razryv_otkr"]["sila"] == "z" and j["S2"]["razryv_otkr"]["sila"] == "polosa_doh"


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True and v.S1.sessii == v.S2.sessii == "osnovnaya"
    assert v.S1.razryv_otkr.sila == "z" and v.S2.razryv_otkr.sila == "polosa_doh"
    i = IDS.index(hid)
    assert (v.S1.ves is not None) is (i >= 10) and (v.S2.ves is not None) is (i >= 10)
    assert (v.S1.razryv_otkr.obem_otkr is not None) is (i < 4) and (v.S2.razryv_otkr.obem_otkr is not None) is (i < 4)


def test_heshi_12_razlichny_i_otlichny_ot_af05():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 12, sorted(h.items())
    assert variant.hesh(variant.zagruzit(VAR / "AF05.json")) not in h.values()


def test_spisok_i_klyuchi_kartochki_kruga_29():
    k = json.loads((VAR / "KARTOCHKA_29.json").read_text(encoding="utf-8"))
    assert k == {"karta": 29, "varianty": IDS, "popytka_nachalo": 945, "opredelenie": "s_dividendami", "shkala": "kalendarnaya",
                 "bez_luchshih_dnej": 3}
    assert sorted(p.stem for p in VAR.glob("AG[0-9][0-9].json")) == IDS
    assert not (set(IDS) & pozdnie_varianty())


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_29_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(324, 324 + len(nomera))) and len(nomera) >= 8
    for tema in ("obem_otkr", "vchera_sigma", "обеим", "`razryv_obem`", "`razryv_vchera`", "`razryv_otkr_ves`", "`razryv_otkr`",
                 "Р1–Р323", "945", "K44", "AF05", "20 дней", "константа движка", "bez_luchshih_dnej", "`null`", "ves"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    s = lambda sid, k, v: (lambda m: m[sid]["razryv_otkr"].__setitem__(k, v))
    top = lambda k, v: (lambda m: m.__setitem__(k, v))
    ves = lambda sid, v: (lambda m: m[sid].__setitem__("ves", {"mnozhitel": v}))
    cases = [
        ("AG01", s("S1", "obem_otkr", {"okno": 20, "maks": 1.5}), ["S1"]), ("AG01", s("S2", "obem_otkr", {"okno": 20, "min": 1.0}), ["S2"]),
        ("AG01", s("S2", "obem_otkr", {"okno": 60, "maks": 1.0}), ["S2"]), ("AG01", lambda m: m["S2"]["razryv_otkr"].pop("obem_otkr"), ["S2"]),
        ("AG02", s("S1", "obem_otkr", None), ["S1"]), ("AG03", s("S2", "obem_otkr", {"okno": 20, "maks": 2.0}), ["S2"]),
        ("AG04", s("S1", "obem_otkr", {"okno": 20, "maks": 1.5}), ["S1"]), ("AG04", s("S2", "obem_otkr", {"okno": 20, "min": 2.5}), ["S2"]),
        ("AG01", s("S1", "vchera", "po"), ["S1"]),
        ("AG05", s("S1", "vchera", "protiv"), ["S1"]), ("AG06", s("S2", "vchera", "po"), ["S2"]),
        ("AG05", lambda m: m["S2"]["razryv_otkr"].pop("vchera"), ["S2"]),
        ("AG07", s("S1", "vchera_sigma", {"min": 1.0}), ["S1"]), ("AG08", s("S2", "vchera_sigma", {"maks": 1.0}), ["S2"]),
        ("AG07", s("S2", "vchera_sigma", {"maks": 1.5}), ["S2"]), ("AG08", s("S1", "vchera_sigma", {"min": 0.5}), ["S1"]),
        ("AG09", s("S1", "vchera", "protiv"), ["S1"]), ("AG09", lambda m: m["S2"]["razryv_otkr"].pop("vchera_sigma"), ["S2"]),
        ("AG10", s("S2", "vchera", "po"), ["S2"]), ("AG10", lambda m: m["S1"]["razryv_otkr"].pop("vchera"), ["S1"]),
        ("AG10", s("S1", "vchera_sigma", {"maks": 1.0}), ["S1"]),
        ("AG11", ves("S2", 2.0), ["S2"]), ("AG11", ves("S1", 1.6), ["S1"]), ("AG12", ves("S2", 1.6), ["S2"]),
        ("AG12", ves("S1", 3.4), ["S1"]), ("AG11", lambda m: m["S1"].pop("ves"), ["S1"]), ("AG12", lambda m: m["S2"].pop("ves"), ["S2"]),
        ("AG05", ves("S1", 2.0), ["S1"]), ("AG01", ves("S2", 1.6), ["S2"]),
        ("AG11", s("S2", "vchera", "po"), ["S2"]), ("AG11", s("S1", "obem_otkr", {"okno": 20, "maks": 1.0}), ["S1"]),
        ("AG05", s("S1", "sila", "polosa_doh"), ["S1"]), ("AG05", s("S2", "sila", "z"), ["S2"]),
        ("AG05", s("S2", "okno", 60), ["S2"]), ("AG05", s("S1", "porog", 2.5), ["S1"]), ("AG05", s("S2", "cel", 1.0), ["S2"]),
        ("AG05", s("S1", "maks_signalov", 3), ["S1"]), ("AG05", s("S2", "vyhod_vremya", "12:00"), ["S2"]),
        ("AG05", s("S2", "podtverzhdenie", True), ["S2"]),
        ("AG05", lambda m: m["S2"].__setitem__("napravleniya", "dlinnye"), ["S2"]),
        ("AG05", top("den", "fajl"), ["den"]), ("AG05", top("dividendy", False), ["dividendy"]),
        ("AG01", top("semejstvo", "razryv_vchera"), ["semejstvo"]), ("AG05", top("semejstvo", "razryv_obem"), ["semejstvo"]),
        ("AG11", top("semejstvo", "razryv_obem"), ["semejstvo"]), ("AG05", top("ogovorka", OGOV["obem"]), ["ogovorka"]),
        ("AG01", top("id", "AG02"), ["id"]), ("AG01", top("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    assert sverit("AG01", zag("AG02"), rows) != [] and sverit("AG11", zag("AG12"), rows) != []
