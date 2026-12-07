"""K15-27, круг 27: 12 карточек `varianty/AE01.json … AE12.json` равны таблицам и разделам «Общее» `KARTOCHKA_27.md`; все 12 читаются
загрузчиком движка (K41: `razryv_otkr.vnutri`, `sila = polosa_10m`, `maks_pozicij` и `ves` у дневных); S1 AE01–AE08 тождественна S1 AC01;
AE09–AE12 отличаются от I06 только `maks_pozicij`, `ves` и служебными полями; список и три ключа карточки; толкования Р305… записаны;
вариант целиком (пара S1+S2 без id, описания, семейства, оговорки) не повторяет ни один прежний.
Ожидание строится из текста карточки (разбор трёх таблиц), не из JSON кругов; AC01 и I06 берутся из файлов только в тестах «отличается от».
Счёта нет: только `variant.zagruzit`, `variant.hesh`.
Мутанты: подмена sila, окна, порога, vnutri (значение, место, отсутствие), maks_pozicij, ves (значение, место, отсутствие), maks_signalov,
cel, vyhod_vremya, maks, stop, otn_10, направлений, семейства, den, dividendy, лишний ключ — ловятся."""
import copy
import dataclasses
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_27.md"
VAR = DOC / "varianty"
IDS = [f"AE{i:02d}" for i in range(1, 13)]
SEM = {"proboj": "razryv_polosa_proboj", "10m": "razryv_polosa_10m", "i06": "i06_ves"}
OGOV = {"proboj": "вариант пробоя полосы разрывом: см. оговорку KARTOCHKA_27",
        "10m": "вариант полосы по 10-минутным барам: см. оговорку KARTOCHKA_27",
        "i06": "вариант I06 с пределом позиций и весом: см. оговорку KARTOCHKA_27"}
I06 = {"tf_signala": "1d", "tf_vhoda": "1d", "sessii": "osnovnaya", "napravleniya": "dlinnye",
       "vhod": {"okno": 50, "porog": 2.0, "razvorot": False, "baza": "otnositelno_indeksa"},
       "trend": {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False},
       "rynok": {"rezhim": "vyshe", "tf": "1d", "okno": 200},
       "vyhod": {"srednyaya": {"tip": "z", "z": 0.5}, "atr_okno": 14, "pauza": 0, "max_bar": 5},
       "parametry": {"rezhim": "postoyannye"}}


def tekst():
    return KARTA.read_text(encoding="utf-8")


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", "."))


def tablicy():
    """{id: dict(sem, ...)} — из трёх таблиц карточки (пробой: 3 колонки; 10m: 3; I06: 3)."""
    t = tekst()
    a = t.split("### Пробой полосы разрывом")[1].split("### Полоса по 10-минутным барам")[0]
    b = t.split("### Полоса по 10-минутным барам")[1].split("### Правило I06 с пределом позиций и весом")[0]
    c = t.split("### Правило I06 с пределом позиций и весом")[1].split("\nФайлы — ")[0]
    r = {}
    for sem, blk in (("proboj", a), ("10m", b), ("i06", c)):
        for ln in blk.split("\n"):
            if re.match(r"^\| AE\d\d \|", ln):
                k = kletki(ln)
                assert len(k) == 3 and k[0] not in r, ln
                if sem == "i06":
                    r[k[0]] = dict(sem=sem, mp=int(k[1]), mn=None if k[2] == "нет" else chislo(k[2]))
                elif sem == "proboj":
                    r[k[0]] = dict(sem=sem, por2=chislo(k[1]), vn=chislo(k[2]))
                else:
                    r[k[0]] = dict(sem=sem, okno2=int(k[1]), por2=chislo(k[2]))
    return r


def zag(hid, papka=VAR):
    return json.loads((papka / f"{hid}.json").read_text(encoding="utf-8"))


def razryv(sila, okno, porog, vnutri=None):
    ro = {"sila": sila, "okno": okno, "porog": porog, "maks": None, "stop": None, "cel": 0.5, "vyhod_vremya": None,
          "maks_signalov": 5, "otnositelno_indeksa": None, "otn_10": None}
    if vnutri is not None:
        ro["vnutri"] = vnutri
    return {"tf_signala": "10m", "tf_vhoda": "10m", "sessii": "osnovnaya", "napravleniya": "obe", "razryv_otkr": ro,
            "trend": {"rezhim": "net"}, "vyhod": {"srednyaya": {"tip": "net"}, "atr_okno": 14, "pauza": 0},
            "parametry": {"rezhim": "postoyannye"}}


def ozhidanie(row, sid):
    """Набор правил S1 или S2 по строке таблицы карточки и общим условиям разделов."""
    s1 = sid == "S1"
    if row["sem"] == "i06":
        r = copy.deepcopy(I06)
        if not s1:
            r["vyhod"]["srednyaya"] = {"tip": "peresechenie"}
        r["maks_pozicij"] = row["mp"]
        if row["mn"] is not None:
            r["ves"] = {"mnozhitel": row["mn"]}
        return r
    if s1:
        return razryv("z", 20, 2.0)
    if row["sem"] == "proboj":
        return razryv("polosa", 20, row["por2"], row["vn"])
    return razryv("polosa_10m", row["okno2"], row["por2"])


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
    if set(j) - {"id", "opisanie", "semejstvo", "ogovorka", "dividendy", "den", "S1", "S2"}:
        bad.append("lishnee")
    return bad


def pozdnie_varianty():
    """Варианты кругов после 27-го — по спискам KARTOCHKA_N.json с N > 27 (новый круг тест не роняет)."""
    return {h for f in VAR.glob("KARTOCHKA_*.json") if int(f.stem.split("_")[1]) > 27
            for h in json.loads(f.read_text(encoding="utf-8"))["varianty"]}


def prezhnie_json():
    pozdnie = pozdnie_varianty()
    return [p for p in VAR.glob("*.json") if not p.stem.startswith("KARTOCHKA") and p.stem not in IDS and p.stem not in pozdnie
            and "sborka" not in json.loads(p.read_text(encoding="utf-8"))]


def razlichiya(a, b, put=""):
    """Множество путей, по которым dict a и b различаются (в том числе отсутствующие ключи)."""
    if not (isinstance(a, dict) and isinstance(b, dict)):
        return set() if a == b else {put}
    r = set()
    for k in set(a) | set(b):
        r |= razlichiya(a.get(k, "<нет>"), b.get(k, "<нет>"), f"{put}/{k}")
    return r


def test_tablicy_12_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = tekst()
    assert "Попытки № 897–920 (12 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 897" in t and '"bez_luchshih_dnej": 3' in t
    assert [rows[h]["sem"] for h in IDS] == ["proboj"] * 4 + ["10m"] * 4 + ["i06"] * 4
    assert [(rows[h]["por2"], rows[h]["vn"]) for h in IDS[:4]] == [(2.0, 1.0), (2.5, 1.5), (2.0, 0.5), (3.0, 1.5)]
    assert [(rows[h]["okno2"], rows[h]["por2"]) for h in IDS[4:8]] == [(39, 3.0), (39, 4.0), (195, 3.0), (195, 4.0)]
    assert [(rows[h]["mp"], rows[h]["mn"]) for h in IDS[8:]] == [(5, 3.4), (8, 2.0), (5, None), (3, 5.0)]
    assert "`razryv_polosa_proboj`" in t and "`razryv_polosa_10m`" in t and "`i06_ves`" in t


@pytest.mark.parametrize("hid", IDS)
def test_ae_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS[:8])
def test_s1_ae01_ae08_tozhdestvenna_ac01(hid):
    assert zag(hid)["S1"] == zag("AC01")["S1"]
    s2 = zag(hid)["S2"]["razryv_otkr"]
    assert s2["sila"] == ("polosa" if hid <= "AE04" else "polosa_10m") and s2["maks_signalov"] == 5
    assert ("vnutri" in s2) == (hid <= "AE04") and "vnutri" not in zag(hid)["S1"]["razryv_otkr"]


@pytest.mark.parametrize("hid,mp,mn", [("AE09", 5, 3.4), ("AE10", 8, 2.0), ("AE11", 5, None), ("AE12", 3, 5.0)])
def test_ae09_ae12_otlichayutsya_ot_i06_tolko_nazvannym(hid, mp, mn):
    nazvano = {"/S1/maks_pozicij", "/S2/maks_pozicij", "/id", "/opisanie", "/semejstvo", "/ogovorka"}
    if mn is not None:
        nazvano |= {"/S1/ves", "/S2/ves"}
    assert razlichiya(zag(hid), zag("I06")) == nazvano, hid
    j = zag(hid)
    assert j["S1"]["maks_pozicij"] == j["S2"]["maks_pozicij"] == mp
    assert (("ves" in j["S1"]) == ("ves" in j["S2"]) == (mn is not None))
    if mn is not None:
        assert j["S1"]["ves"] == j["S2"]["ves"] == {"mnozhitel": mn} and mn * mp <= 17 + 1e-12


def test_ves_tolko_u_dnevnyh():
    assert all("ves" not in zag(h)[s] and "maks_pozicij" not in zag(h)[s] for h in IDS[:8] for s in ("S1", "S2"))


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True and v.S1.sessii == v.S2.sessii == "osnovnaya"
    i = IDS.index(hid)
    if i < 8:
        assert v.S1.razryv_otkr.sila == "z" and v.S2.razryv_otkr.sila == ("polosa" if i < 4 else "polosa_10m")
        assert v.S1.tf_signala == v.S2.tf_vhoda == "10m" and v.S1.ves is None and v.S2.ves is None
        assert v.S2.razryv_otkr.vnutri == ([1.0, 1.5, 0.5, 1.5][i] if i < 4 else None)
    else:
        assert v.S1.razryv_otkr is None and v.S1.tf_signala == v.S2.tf_vhoda == "1d"
        assert v.S1.maks_pozicij == v.S2.maks_pozicij == (5, 8, 5, 3)[i - 8]
        assert (v.S1.ves is None) == (v.S2.ves is None) == (hid == "AE11")


def test_osobye_stroki_po_tekstu_karty():
    z = lambda h: variant.zagruzit(VAR / f"{h}.json")
    for h, okno, porog in (("AE05", 39, 3.0), ("AE06", 39, 4.0), ("AE07", 195, 3.0), ("AE08", 195, 4.0)):
        b = z(h).S2.razryv_otkr
        assert (b.okno, b.porog, b.cel, b.maks_signalov) == (okno, porog, 0.5, 5), h
    for h, mp, mn in (("AE09", 5, 3.4), ("AE10", 8, 2.0), ("AE12", 3, 5.0)):
        for s in (z(h).S1, z(h).S2):
            assert s.maks_pozicij == mp and s.ves.mnozhitel == mn, h


def test_heshi_12_razlichny_i_otlichny_ot_prezhnih():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 12, sorted(h.items())
    prezhnie = prezhnie_json()
    chuzhie = {variant.hesh(variant.zagruzit(p)) for p in prezhnie}
    assert len(prezhnie) >= 390 and len(chuzhie) >= 390
    assert not (set(h.values()) & chuzhie)


def blok(v):
    """Правила без id, описания, семейства, оговорки: (den, dividendy, S1, S2) — нормализованно, с умолчаниями загрузчика."""
    return (v.den, v.dividendy, dataclasses.asdict(v.S1), dataclasses.asdict(v.S2))


def test_net_povtorov_prezhnih_pravil_celikom():
    prezhnie = {p.stem: blok(variant.zagruzit(p)) for p in prezhnie_json()}
    assert len(prezhnie) >= 390
    for hid in IDS:
        b = blok(variant.zagruzit(VAR / f"{hid}.json"))
        sovpali = sorted(k for k, p in prezhnie.items() if p == b)
        assert sovpali == [], (hid, sovpali)
    novye = [blok(variant.zagruzit(VAR / f"{hid}.json")) for hid in IDS]
    assert all(novye[i] != novye[j] for i in range(12) for j in range(i))
    assert all(n[2] != n[3] for n in novye)
    q14 = blok(variant.zagruzit(VAR / "Q14.json"))                                    # самопроверка ловушки
    assert [k for k, p in prezhnie.items() if p == q14] == ["Q14"]


def test_spisok_i_klyuchi_kartochki_kruga_27():
    k = json.loads((VAR / "KARTOCHKA_27.json").read_text(encoding="utf-8"))
    assert k == {"karta": 27, "varianty": IDS, "popytka_nachalo": 897, "opredelenie": "s_dividendami", "shkala": "kalendarnaya",
                 "bez_luchshih_dnej": 3}
    assert len(k["varianty"]) == 12 and sorted(p.stem for p in VAR.glob("AE[0-9][0-9].json")) == IDS


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_27_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(305, 305 + len(nomera))) and len(nomera) >= 8
    for tema in ("maks_pozicij", "`ves", "обеим стратегиям", "AE11", "без веса", "строго ниже", "строго выше", "`polosa_10m`", "`vnutri`",
                 "`razryv_polosa_proboj`", "`razryv_polosa_10m`", "`i06_ves`", "`indeks`", "`razryv_otkr`", "Р1–Р304", "897", "K41",
                 "sessii = osnovnaya", "den = osnovnaya", "bez_luchshih_dnej", "`null`", "AC01", "I06"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    s = lambda sid, blok_, k, v: (lambda m: m[sid][blok_].__setitem__(k, v))
    top = lambda sid, k, v: (lambda m: m[sid].__setitem__(k, v))
    cases = [
        ("AE01", s("S2", "razryv_otkr", "sila", "polosa_10m"), ["S2"]), ("AE05", s("S2", "razryv_otkr", "sila", "polosa"), ["S2"]),
        ("AE01", s("S1", "razryv_otkr", "sila", "polosa"), ["S1"]), ("AE01", s("S2", "razryv_otkr", "okno", 60), ["S2"]),
        ("AE05", s("S2", "razryv_otkr", "okno", 195), ["S2"]), ("AE07", s("S2", "razryv_otkr", "okno", 39), ["S2"]),
        ("AE02", s("S2", "razryv_otkr", "porog", 2.0), ["S2"]), ("AE06", s("S2", "razryv_otkr", "porog", 3.0), ["S2"]),
        ("AE08", s("S2", "razryv_otkr", "porog", 3.0), ["S2"]), ("AE01", s("S1", "razryv_otkr", "porog", 2.5), ["S1"]),
        ("AE01", s("S2", "razryv_otkr", "vnutri", 1.5), ["S2"]), ("AE03", s("S2", "razryv_otkr", "vnutri", 1.0), ["S2"]),
        ("AE04", lambda m: m["S2"]["razryv_otkr"].pop("vnutri"), ["S2"]), ("AE01", s("S1", "razryv_otkr", "vnutri", 1.0), ["S1"]),
        ("AE05", s("S2", "razryv_otkr", "vnutri", 1.0), ["S2"]), ("AE01", s("S2", "razryv_otkr", "vnutri", None), ["S2"]),
        ("AE01", s("S2", "razryv_otkr", "maks_signalov", 7), ["S2"]), ("AE05", s("S1", "razryv_otkr", "maks_signalov", 3), ["S1"]),
        ("AE01", s("S2", "razryv_otkr", "cel", None), ["S2"]), ("AE05", s("S1", "razryv_otkr", "vyhod_vremya", "15:50"), ["S1"]),
        ("AE01", s("S2", "razryv_otkr", "maks", 6.0), ["S2"]), ("AE05", s("S1", "razryv_otkr", "stop", 1.0), ["S1"]),
        ("AE06", s("S2", "razryv_otkr", "otn_10", True), ["S2"]), ("AE01", top("S2", "ves", {"mnozhitel": 2.0}), ["S2"]),
        ("AE05", top("S1", "maks_pozicij", 5), ["S1"]), ("AE01", top("S1", "napravleniya", "dlinnye"), ["S1"]),
        ("AE05", top("S2", "tf_signala", "1d"), ["S2"]), ("AE01", lambda m: m["S2"].pop("razryv_otkr"), ["S2"]),
        ("AE09", top("S1", "maks_pozicij", 8), ["S1"]), ("AE09", top("S2", "maks_pozicij", 3), ["S2"]),
        ("AE10", lambda m: m["S1"].pop("maks_pozicij"), ["S1"]), ("AE12", lambda m: m["S2"].pop("maks_pozicij"), ["S2"]),
        ("AE09", s("S1", "ves", "mnozhitel", 2.0), ["S1"]), ("AE09", s("S2", "ves", "mnozhitel", 2.0), ["S2"]),
        ("AE10", s("S2", "ves", "mnozhitel", 3.4), ["S2"]), ("AE12", s("S1", "ves", "mnozhitel", 3.4), ["S1"]),
        ("AE09", lambda m: m["S1"].pop("ves"), ["S1"]), ("AE10", lambda m: m["S2"].pop("ves"), ["S2"]),
        ("AE11", top("S1", "ves", {"mnozhitel": 3.4}), ["S1"]), ("AE11", top("S2", "ves", {"mnozhitel": 3.4}), ["S2"]),
        ("AE11", top("S1", "maks_pozicij", 3), ["S1"]), ("AE09", s("S2", "vhod", "porog", 2.5), ["S2"]),
        ("AE10", s("S1", "vhod", "okno", 20), ["S1"]), ("AE12", s("S2", "vyhod", "max_bar", 3), ["S2"]),
        ("AE09", lambda m: m["S2"]["vyhod"].__setitem__("srednyaya", {"tip": "z", "z": 0.5}), ["S2"]),
        ("AE09", top("S1", "napravleniya", "obe"), ["S1"]), ("AE10", top("S2", "rynok", {"rezhim": "net"}), ["S2"]),
        ("AE01", lambda m: m.__setitem__("den", "fajl"), ["den"]), ("AE01", lambda m: m.__setitem__("dividendy", False), ["dividendy"]),
        ("AE01", lambda m: m.__setitem__("semejstvo", "razryv_polosa_10m"), ["semejstvo"]),
        ("AE05", lambda m: m.__setitem__("semejstvo", "razryv_polosa_proboj"), ["semejstvo"]),
        ("AE11", lambda m: m.__setitem__("semejstvo", "indeks"), ["semejstvo"]),
        ("AE09", lambda m: m.__setitem__("semejstvo", "1d_rynok_div"), ["semejstvo"]),
        ("AE01", lambda m: m.__setitem__("ogovorka", OGOV["i06"]), ["ogovorka"]),
        ("AE01", lambda m: m.__setitem__("id", "AE02"), ["id"]), ("AE01", lambda m: m.__setitem__("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    assert sverit("AE01", zag("AE02"), rows) != []                                    # карточка другого варианта
    assert zag("AE09")["S1"]["ves"] == {"mnozhitel": 3.4} and zag("AE11")["S2"]["maks_pozicij"] == 5
