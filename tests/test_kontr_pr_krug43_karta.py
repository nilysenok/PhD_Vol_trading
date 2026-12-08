"""K15-43, круг 43: 9 карточек `varianty/AU01.json … AU09.json` равны таблицам `KARTOCHKA_43.md`; все 9 читаются загрузчиком движка
(K60: `razryv_otkr.sklonnost`, `razryv_otkr.bez_bumag`, `razryv_otkr.filtr_korotkih`; K56: `ves.posle`; K55: `zapas_do_celi`; K48: `zapret_korotkih`, `porog_storon`);
база = AR01 (всё его содержимое); отличие — одно поле по карточке, у обеих стратегий; хэши различны; толкования Р432… записаны.
Списки `bez_bumag` (AU04–AU06): строятся здесь по правилу карточки из таблицы Σ_i, n_i в `KRUG_43_opredeleniya.md` (Р435) и равны списками в JSON и в тексте толкований (Р436);
число сделок AR01 по таблице — 60 / 55.
Ожидание строится из текста карточки (разбор трёх таблиц) и таблицы толкований, не из JSON кругов; AR01 берётся из файла только в тестах «база».
Счёта нет: только `variant.zagruzit`, `variant.hesh`. Мутанты: подмена поля, значения, списка, режима, стратегии, семейства — ловятся."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_43.md"
TOLK = DOC / "KRUG_43_opredeleniya.md"
VAR = DOC / "varianty"
IDS = [f"AU{i:02d}" for i in range(1, 10)]
SEM = {"sk": "razryv_sklonnost", "bb": "razryv_bez_bumag", "fk": "razryv_filtr_korotkih"}
OGOV = {"sk": "вариант склонности к возврату: см. оговорку KARTOCHKA_43",
        "bb": "вариант постоянного отбора бумаг: см. оговорку KARTOCHKA_43",
        "fk": "вариант фильтра коротких по тренду: см. оговорку KARTOCHKA_43"}
SLUZH = {"id", "opisanie", "semejstvo", "ogovorka"}
SEMID = ["sk"] * 3 + ["bb"] * 3 + ["fk"] * 3
POSLE = {"ishod": "ubytok", "dnej": 2, "koef": 0.5}
PRAVILA = {"убыточные на разработке": "neg", "убыточные либо меньше двух сделок": "neg_or_few", "три худшие": "worst3"}


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", ".").replace("−", "-"))


def strok(blk):
    return [kletki(ln) for ln in blk.split("\n") if re.match(r"^\| AU\d\d \|", ln)]


def tablicy():
    """{id: dict(sem, ...)} — из трёх таблиц карточки."""
    t = KARTA.read_text(encoding="utf-8")
    a = t.split("### Склонность к возврату (семейство")[1].split("### Постоянный отбор бумаг (семейство")[0]
    b = t.split("### Постоянный отбор бумаг (семейство")[1].split("### Фильтр коротких (семейство")[0]
    c = t.split("### Фильтр коротких (семейство")[1].split("\nФайлы —")[0]
    r = {}
    for k in strok(a):
        assert len(k) == 2, k
        r[k[0]] = dict(sem="sk", c=chislo(k[1]))
    for k in strok(b):
        assert len(k) == 2 and k[1] in PRAVILA, k
        r[k[0]] = dict(sem="bb", pravilo=PRAVILA[k[1]])
    for k in strok(c):
        assert len(k) == 3 and k[1].strip("`") in ("trend", "rynok") and k[2].strip("`") in ("nizhe", "vyshe"), k
        r[k[0]] = dict(sem="fk", vid=k[1].strip("`"), znak=k[2].strip("`"))
    return r


def tablica_sigma():
    """{S1: {тикер: (Σ, n)}, S2: …} и итоги n — из таблицы Р435 в толкованиях."""
    t = TOLK.read_text(encoding="utf-8")
    out, itogo = {"S1": {}, "S2": {}}, None
    for ln in t.split("\n"):
        k = kletki(ln) if ln.startswith("|") else []
        if len(k) == 5 and re.match(r"^[A-Z]{4}$", k[0]):
            out["S1"][k[0]] = (chislo(k[1]), int(k[2]))
            out["S2"][k[0]] = (chislo(k[3]), int(k[4]))
        if len(k) == 5 and k[0] == "итого n":
            itogo = (int(k[2]), int(k[4]))
    return out, itogo


def spisok(pravilo, tab):
    """Список bez_bumag по правилу карточки из таблицы {тикер: (Σ, n)} (по алфавиту)."""
    if pravilo == "neg":
        return sorted(t for t, (s, n) in tab.items() if s < 0)
    if pravilo == "neg_or_few":
        return sorted(t for t, (s, n) in tab.items() if s < 0 or n < 2)
    haz = sorted((s, t) for t, (s, n) in tab.items() if n >= 1)
    return sorted(t for s, t in haz[:3])


def spiski_tolkovanij():
    """{id: {S1: [...], S2: [...]}} — списки из текста Р436."""
    t = TOLK.read_text(encoding="utf-8")
    r = {}
    for hid in ("AU04", "AU05"):
        m = re.search(rf"^- {hid} \([^)]*\): S1 — ([A-Z, ]+); S2 — ([A-Z, ]+)\.$", t, re.M)
        assert m, hid
        r[hid] = {"S1": m.group(1).split(", "), "S2": m.group(2).split(", ")}
    m = re.search(r"В JSON: S1 \[([A-Z, ]+)\], S2 \[([A-Z, ]+)\]\.", t)
    assert m
    r["AU06"] = {"S1": m.group(1).split(", "), "S2": m.group(2).split(", ")}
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
    sem = row["sem"]
    if sem == "sk":
        ro["sklonnost"] = {"okno": 250, "maks": row["c"]}
    elif sem == "bb":
        ro["bez_bumag"] = spisok(row["pravilo"], tablica_sigma()[0][sid])
    else:
        ro["filtr_korotkih"] = {"vid": row["vid"], "okno": 50, "znak": row["znak"]}
    return {"tf_signala": "10m", "tf_vhoda": "10m", "sessii": "osnovnaya", "napravleniya": "obe", "razryv_otkr": ro,
            "ves": {"mnozhitel": [2.6, 2.2][i], "posle": dict(POSLE)}, "trend": {"rezhim": "net"},
            "vyhod": {"srednyaya": {"tip": "net"}, "atr_okno": 14, "pauza": 0}, "parametry": {"rezhim": "postoyannye"}}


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
    """Варианты кругов после 43-го — по спискам KARTOCHKA_N.json с N > 43."""
    return {h for f in VAR.glob("KARTOCHKA_*.json") if int(f.stem.split("_")[1]) > 43
            for h in json.loads(f.read_text(encoding="utf-8"))["varianty"]}


def test_tablicy_9_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = KARTA.read_text(encoding="utf-8")
    assert "Попытки № 1239–1256 (9 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 1239" in t and '"bez_luchshih_dnej": 3' in t
    assert [rows[h]["sem"] for h in IDS] == SEMID
    assert [rows[h]["c"] for h in IDS[:3]] == [0.0, -0.05, -0.10]
    assert [rows[h]["pravilo"] for h in IDS[3:6]] == ["neg", "neg_or_few", "worst3"]
    assert [(rows[h]["vid"], rows[h]["znak"]) for h in IDS[6:]] == [("trend", "nizhe"), ("trend", "vyshe"), ("rynok", "nizhe")]


@pytest.mark.parametrize("hid", IDS)
def test_au_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS)
def test_baza_ar01_vse_polya(hid):
    """Всё, что есть в AR01, есть в варианте; отличие — одно поле по карточке, у обеих стратегий; вес 2,6 / 2,2."""
    j, ar = zag(hid), zag("AR01")
    assert set(j) == set(ar) and all(j[k] == ar[k] for k in set(ar) - SLUZH - {"S1", "S2"})
    sem = tablicy()[hid]["sem"]
    novoe = {"sk": "sklonnost", "bb": "bez_bumag", "fk": "filtr_korotkih"}[sem]
    for sid in ("S1", "S2"):
        ro, ro0 = j[sid]["razryv_otkr"], ar[sid]["razryv_otkr"]
        assert all(ro[k] == v for k, v in ro0.items())
        assert set(ro) - set(ro0) == {novoe}
        for k in ("trend", "vyhod", "parametry", "tf_signala", "tf_vhoda", "sessii", "napravleniya", "ves"):
            assert j[sid][k] == ar[sid][k]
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
        assert s.ves.mnozhitel == [2.6, 2.2][i] and s.ves.tormoz is None and (ro.ili is not None) == (i == 0)
        if row["sem"] == "sk":
            assert (ro.sklonnost.okno, ro.sklonnost.maks) == (250, row["c"])
        else:
            assert ro.sklonnost is None
        if row["sem"] == "bb":
            assert list(ro.bez_bumag) == spisok(row["pravilo"], tablica_sigma()[0][("S1", "S2")[i]]) and len(ro.bez_bumag) > 0
        else:
            assert ro.bez_bumag is None
        if row["sem"] == "fk":
            assert (ro.filtr_korotkih.vid, ro.filtr_korotkih.okno, ro.filtr_korotkih.znak) == (row["vid"], 50, row["znak"])
        else:
            assert ro.filtr_korotkih is None


def test_tablica_i_spiski_v_tolkovaniyah():
    """Таблица Σ_i, n_i — 17 бумаг у каждой стратегии, суммы n_i = 60 / 55; бумаги те же, что в загрузчике; Σ согласованы с n (n = 0 — Σ = 0)."""
    tab, itogo = tablica_sigma()
    assert sorted(tab["S1"]) == sorted(tab["S2"]) == sorted(variant.BUMAGI) and len(tab["S1"]) == 17
    assert itogo == (60, 55)
    assert (sum(n for s, n in tab["S1"].values()), sum(n for s, n in tab["S2"].values())) == (60, 55)
    assert all(s == 0 for s, n in tab["S1"].values() if n == 0) and all(s == 0 for s, n in tab["S2"].values() if n == 0)
    for t in variant.BUMAGI:     # Σ_i S2 отличается от S1 только у бумаг, где у S1 есть стороны, которых нет у S2
        if tab["S1"][t] != tab["S2"][t]:
            assert t in ("AFLT", "MTSS", "SBER", "VTBR")


@pytest.mark.parametrize("hid", IDS[3:6])
def test_spiski_ravny_pravilu_i_tolkovaniyam(hid):
    """Список в JSON = правило карточки по таблице = список в тексте толкований; три списка не пусты; S1 и S2 независимы там, где таблицы различны."""
    tab, _ = tablica_sigma()
    pr, zapisano = tablicy()[hid]["pravilo"], spiski_tolkovanij()[hid]
    for sid in ("S1", "S2"):
        assert zag(hid)[sid]["razryv_otkr"]["bez_bumag"] == spisok(pr, tab[sid]) == zapisano[sid] != []
    if hid == "AU04":
        assert zag(hid)["S1"]["razryv_otkr"]["bez_bumag"] == ["MOEX", "OGKB", "RTKM", "VTBR"]
    if hid == "AU05":
        assert zag(hid)["S1"]["razryv_otkr"]["bez_bumag"] != zag(hid)["S2"]["razryv_otkr"]["bez_bumag"]
    if hid == "AU06":
        assert len(zag(hid)["S1"]["razryv_otkr"]["bez_bumag"]) == len(zag(hid)["S2"]["razryv_otkr"]["bez_bumag"]) == 3


def test_pravilo_spiskov_myutanty():
    """Правило отбора на синтетической таблице с известным ответом; мутанты (≤ вместо <, без n < 2, SBER с n = 0 в худших, порядок) отличаются."""
    tab = {"AAAA": (-1.0, 3), "BBBB": (0.0, 2), "CCCC": (2.0, 1), "DDDD": (-3.0, 1), "EEEE": (0.0, 0), "FFFF": (-0.5, 5), "GGGG": (1.0, 4)}
    assert spisok("neg", tab) == ["AAAA", "DDDD", "FFFF"]
    assert spisok("neg_or_few", tab) == ["AAAA", "CCCC", "DDDD", "EEEE", "FFFF"]
    assert spisok("worst3", tab) == ["AAAA", "DDDD", "FFFF"]
    assert spisok("worst3", {**tab, "EEEE": (-9.0, 0)}) == ["AAAA", "DDDD", "FFFF"]      # n = 0 в худшие не входит
    assert spisok("neg", {"AAAA": (0.0, 2)}) == [] and spisok("neg_or_few", {"AAAA": (0.0, 2)}) == []     # Σ = 0 не «меньше нуля»; n = 2 не «меньше двух»
    assert spisok("worst3", {"BBBB": (-1.0, 1), "AAAA": (-1.0, 1), "CCCC": (-1.0, 1), "DDDD": (-1.0, 1)}) == ["AAAA", "BBBB", "CCCC"]   # равенство — по алфавиту


def test_heshi_9_razlichny_i_otlichny_ot_baz():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 9, sorted(h.items())
    for baza in ("AJ03", "AK01", "AK12", "AL01", "AM01", "AP07", "AQ08", "AR01", "AR02", "AR09", "AS01", "AS04", "AS07", "AT01", "AT04", "AT07"):
        assert variant.hesh(variant.zagruzit(VAR / f"{baza}.json")) not in h.values()


def test_spisok_i_klyuchi_kartochki_kruga_43():
    k = json.loads((VAR / "KARTOCHKA_43.json").read_text(encoding="utf-8"))
    assert k == {"karta": 43, "varianty": IDS, "popytka_nachalo": 1239, "opredelenie": "s_dividendami", "shkala": "kalendarnaya",
                 "bez_luchshih_dnej": 3}
    assert sorted(p.stem for p in VAR.glob("AU[0-9][0-9].json")) == IDS
    assert not (set(IDS) & pozdnie_varianty())


def test_tolkovaniya_zapisany():
    t = TOLK.read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(432, 432 + len(nomera))) and len(nomera) >= 8
    for tema in ("sklonnost", "bez_bumag", "filtr_korotkih", "zapas_do_celi", "zapret_korotkih", "porog_storon", "обеих стратегий", "mnozhitel",
                 "AR01", "`razryv_sklonnost`", "`razryv_bez_bumag`", "`razryv_filtr_korotkih`", "`razryv_otkr`", "Р1–Р431", "1239", "K60",
                 "AJ03", "bez_luchshih_dnej", "2,6", "2,2", "Σ_i", "n_i", "следующий бар", "на единицу веса", "60", "55", "≥ 2022 не читались"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    ro = lambda sid, k, v: (lambda m: m[sid]["razryv_otkr"].__setitem__(k, v))
    top = lambda k, v: (lambda m: m.__setitem__(k, v))
    pop = lambda sid, k: (lambda m: m[sid]["razryv_otkr"].pop(k))
    bb = lambda hid, sid: zag(hid)[sid]["razryv_otkr"]["bez_bumag"]
    cases = [
        ("AU01", ro("S1", "sklonnost", {"okno": 250, "maks": -0.05}), ["S1"]), ("AU01", ro("S2", "sklonnost", {"okno": 125, "maks": 0.0}), ["S2"]),
        ("AU01", pop("S1", "sklonnost"), ["S1"]), ("AU01", ro("S2", "sklonnost", {"okno": 250, "maks": 0.05}), ["S2"]),
        ("AU02", ro("S1", "sklonnost", {"okno": 250, "maks": 0.05}), ["S1"]), ("AU02", ro("S2", "sklonnost", {"okno": 250, "maks": -0.10}), ["S2"]),
        ("AU03", ro("S1", "sklonnost", {"okno": 500, "maks": -0.10}), ["S1"]), ("AU03", ro("S2", "sklonnost", {"okno": 250, "maks": -0.05}), ["S2"]),
        ("AU04", ro("S1", "bez_bumag", bb("AU04", "S1")[:-1]), ["S1"]), ("AU04", ro("S2", "bez_bumag", bb("AU06", "S2")), ["S2"]),
        ("AU04", ro("S1", "bez_bumag", bb("AU05", "S1")), ["S1"]), ("AU04", ro("S2", "bez_bumag", list(reversed(bb("AU04", "S2")))), ["S2"]),
        ("AU04", ro("S2", "bez_bumag", bb("AU04", "S2") + ["SBER"]), ["S2"]), ("AU04", pop("S2", "bez_bumag"), ["S2"]),
        ("AU05", ro("S1", "bez_bumag", bb("AU05", "S2")), ["S1"]), ("AU05", ro("S2", "bez_bumag", bb("AU05", "S1")), ["S2"]),
        ("AU05", ro("S1", "bez_bumag", bb("AU04", "S1")), ["S1"]), ("AU05", ro("S2", "bez_bumag", []), ["S2"]),
        ("AU06", ro("S1", "bez_bumag", bb("AU06", "S2")), ["S1"]), ("AU06", ro("S2", "bez_bumag", bb("AU06", "S1")), ["S2"]),
        ("AU06", ro("S1", "bez_bumag", bb("AU06", "S1") + ["VTBR"]), ["S1"]), ("AU06", ro("S2", "bez_bumag", ["MOEX", "RTKM", "OGKB"]), ["S2"]),
        ("AU07", ro("S1", "filtr_korotkih", {"vid": "trend", "okno": 50, "znak": "vyshe"}), ["S1"]),
        ("AU07", ro("S2", "filtr_korotkih", {"vid": "rynok", "okno": 50, "znak": "nizhe"}), ["S2"]),
        ("AU07", ro("S1", "filtr_korotkih", {"vid": "trend", "okno": 20, "znak": "nizhe"}), ["S1"]),
        ("AU08", ro("S2", "filtr_korotkih", {"vid": "trend", "okno": 50, "znak": "nizhe"}), ["S2"]), ("AU08", pop("S1", "filtr_korotkih"), ["S1"]),
        ("AU09", ro("S1", "filtr_korotkih", {"vid": "trend", "okno": 50, "znak": "nizhe"}), ["S1"]),
        ("AU09", ro("S2", "filtr_korotkih", {"vid": "rynok", "okno": 50, "znak": "vyshe"}), ["S2"]),
        ("AU09", ro("S2", "filtr_dlinnyh", {"vid": "rynok", "okno": 50, "znak": "nizhe"}), ["S2"]),
        ("AU09", pop("S1", "zapas_do_celi"), ["S1"]), ("AU09", ro("S2", "maks_signalov", 7), ["S2"]),
        ("AU09", ro("S1", "porog_storon", {"dlinnye": 2.0, "korotkie": 2.0}), ["S1"]), ("AU06", ro("S2", "zapret_korotkih", False), ["S2"]),
        ("AU04", ro("S1", "ili", None), ["S1"]),
        ("AU07", lambda m: m["S1"].__setitem__("napravleniya", "dlinnye"), ["S1"]),
        ("AU03", lambda m: m["S2"]["ves"].__setitem__("mnozhitel", 2.5), ["S2"]),
        ("AU03", lambda m: m["S1"]["ves"].__setitem__("tormoz", {"prosadka": 1.0, "koef": 0.5}), ["S1"]),
        ("AU06", top("den", "fajl"), ["den"]), ("AU06", top("dividendy", False), ["dividendy"]),
        ("AU01", top("semejstvo", "razryv_bez_bumag"), ["semejstvo"]), ("AU04", top("semejstvo", "razryv_sklonnost_x"), ["semejstvo"]),
        ("AU07", top("ogovorka", OGOV["bb"]), ["ogovorka"]), ("AU01", top("id", "AU02"), ["id"]),
        ("AU01", top("lishnee", 1), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    for a, b in (("AU01", "AU02"), ("AU01", "AU03"), ("AU04", "AU05"), ("AU04", "AU06"), ("AU07", "AU08"), ("AU07", "AU09"), ("AU03", "AU06")):
        assert sverit(a, zag(b), rows) != []
