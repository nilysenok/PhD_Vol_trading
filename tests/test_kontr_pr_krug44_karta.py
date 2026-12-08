"""K15-44, круг 44: 9 карточек `varianty/AV01.json … AV09.json` равны таблицам `KARTOCHKA_44.md`; все 9 читаются загрузчиком движка
(K61: `razryv_otkr.dobor`, `razryv_otkr.tolpa`, сборка с членом AR01; K61b: ключ члена `ispolnenie`; K56: `ves.posle`; K55: `zapas_do_celi`; K48: `zapret_korotkih`, `porog_storon`).
AV01–AV06 = AR01 (всё его содержимое) + одно поле у обеих стратегий; AV07–AV09 — блок `sborka` по образцу W02: члены AR01 (вес 1, `otkrytie_t1`) и I06 (вес w, `zakrytie_t`) по стратегии.
Ожидание строится из текста карточки (разбор трёх таблиц), не из JSON кругов; AR01 берётся из файла только в тестах «база». Счёта нет: только загрузчики и хэши.
Мутанты: подмена поля, значения, члена, веса, исполнения, стратегии, семейства — ловятся."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import sborka_zagruzka as sz, variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_44.md"
TOLK = DOC / "KRUG_44_opredeleniya.md"
VAR = DOC / "varianty"
IDS = [f"AV{i:02d}" for i in range(1, 10)]
SEMID = ["do"] * 3 + ["tl"] * 3 + ["sb"] * 3
SEM = {"do": "razryv_dobor", "tl": "razryv_tolpa", "sb": "sborka_razryv_i06"}
OGOV = {"do": "вариант добора: см. оговорку KARTOCHKA_44", "tl": "вариант сильнейших сигналов людных дней: см. оговорку KARTOCHKA_44"}
OGOV_SB = ("I06 уже открыт на 2022–03.02.2026 (0,40 / 0,41), сборка на этом периоде не слепая; на разработке I06 — 0,55; "
           "вариант сборки с правилом I06: см. оговорку KARTOCHKA_44")
SLUZH = {"id", "opisanie", "semejstvo", "ogovorka"}
POSLE = {"ishod": "ubytok", "dnej": 2, "koef": 0.5}


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", ".").replace("−", "-"))


def strok(blk):
    return [kletki(ln) for ln in blk.split("\n") if re.match(r"^\| AV\d\d \|", ln)]


def tablicy():
    """{id: dict(sem, ...)} — из трёх таблиц карточки."""
    t = KARTA.read_text(encoding="utf-8")
    a = t.split("### Добор (семейство")[1].split("### Сильнейшие сигналы людных дней (семейство")[0]
    b = t.split("### Сильнейшие сигналы людных дней (семейство")[1].split("### Сборка с I06 (семейство")[0]
    c = t.split("### Сборка с I06 (семейство")[1].split("\nФайлы —")[0]
    r = {}
    for k in strok(a):
        assert len(k) == 3, k
        r[k[0]] = dict(sem="do", shag=chislo(k[1]), dolya=chislo(k[2]))
    for k in strok(b):
        assert len(k) == 2 and re.fullmatch(r"\d", k[1]), k
        r[k[0]] = dict(sem="tl", brat=int(k[1]))
    for k in strok(c):
        assert len(k) == 2, k
        r[k[0]] = dict(sem="sb", w=chislo(k[1]))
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
    if row["sem"] == "do":
        ro["dobor"] = {"shag": row["shag"], "dolya": row["dolya"]}
    else:
        ro["tolpa"] = {"brat": row["brat"]}
    return {"tf_signala": "10m", "tf_vhoda": "10m", "sessii": "osnovnaya", "napravleniya": "obe", "razryv_otkr": ro,
            "ves": {"mnozhitel": [2.6, 2.2][i], "posle": dict(POSLE)}, "trend": {"rezhim": "net"},
            "vyhod": {"srednyaya": {"tip": "net"}, "atr_okno": 14, "pauza": 0}, "parametry": {"rezhim": "postoyannye"}}


def chleny(w, sid):
    return [{"variant": "AR01", "strategiya": sid, "ves": 1.0, "ispolnenie": "otkrytie_t1"},
            {"variant": "I06", "strategiya": sid, "ves": w, "ispolnenie": "zakrytie_t"}]


def sverit(hid, j, rows):
    """Список расхождений карточки j (dict) с ожиданием из таблицы карточки. Пусто — равна."""
    row, bad = rows[hid], []
    sem = row["sem"]
    if j.get("id") != hid:
        bad.append("id")
    if j.get("semejstvo") != SEM[sem]:
        bad.append("semejstvo")
    if j.get("ogovorka") != (OGOV_SB if sem == "sb" else OGOV[sem]):
        bad.append("ogovorka")
    op = j.get("opisanie", "")
    if hid not in op or SEM[sem] not in op or (sem != "sb" and "`den = osnovnaya`" not in op):
        bad.append("opisanie")
    if sem == "sb":
        if set(j) != SLUZH | {"sborka"}:
            bad.append("lishnee")
        for sid in ("S1", "S2"):
            if j.get("sborka", {}).get(sid) != chleny(row["w"], sid):
                bad.append(sid)
        if set(j.get("sborka", {})) != {"S1", "S2"}:
            bad.append("sborka")
        return bad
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
    """Варианты кругов после 44-го — по спискам KARTOCHKA_N.json с N > 44."""
    return {h for f in VAR.glob("KARTOCHKA_*.json") if int(f.stem.split("_")[1]) > 44
            for h in json.loads(f.read_text(encoding="utf-8"))["varianty"]}


def test_tablicy_9_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = KARTA.read_text(encoding="utf-8")
    assert "Попытки № 1257–1274 (9 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 1257" in t and '"bez_luchshih_dnej": 3' in t
    assert [rows[h]["sem"] for h in IDS] == SEMID
    assert [(rows[h]["shag"], rows[h]["dolya"]) for h in IDS[:3]] == [(0.25, 0.3), (0.5, 0.3), (1.0, 0.3)]
    assert [rows[h]["brat"] for h in IDS[3:6]] == [1, 2, 3]
    assert [rows[h]["w"] for h in IDS[6:]] == [0.25, 0.5, 1.0]


@pytest.mark.parametrize("hid", IDS)
def test_av_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS[:6])
def test_baza_ar01_vse_polya(hid):
    """Всё, что есть в AR01, есть в варианте; отличие — одно поле по карточке, у обеих стратегий; вес 2,6 / 2,2."""
    j, ar = zag(hid), zag("AR01")
    assert set(j) == set(ar) and all(j[k] == ar[k] for k in set(ar) - SLUZH - {"S1", "S2"})
    novoe = "dobor" if tablicy()[hid]["sem"] == "do" else "tolpa"
    for sid in ("S1", "S2"):
        ro, ro0 = j[sid]["razryv_otkr"], ar[sid]["razryv_otkr"]
        assert all(ro[k] == v for k, v in ro0.items())
        assert set(ro) - set(ro0) == {novoe}
        for k in ("trend", "vyhod", "parametry", "tf_signala", "tf_vhoda", "sessii", "napravleniya", "ves"):
            assert j[sid][k] == ar[sid][k]
        assert ro["zapas_do_celi"] == 0.3 and ro["zapret_korotkih"] is True and ro["maks_signalov"] == 5
        assert ro["porog_storon"] == {"dlinnye": 2.5, "korotkie": 2.0}
    assert j["S1"]["razryv_otkr"]["ili"] == ar["S1"]["razryv_otkr"]["ili"] and "ili" not in j["S2"]["razryv_otkr"]


@pytest.mark.parametrize("hid", IDS[:6])
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True and v.S1.sessii == v.S2.sessii == "osnovnaya"
    row = tablicy()[hid]
    for i, s in enumerate((v.S1, v.S2)):
        ro = s.razryv_otkr
        assert ro.zapret_korotkih is not None and ro.porog_storon is not None and ro.zapas_do_celi == 0.3 and ro.maks_signalov == 5
        assert (s.ves.posle.ishod, s.ves.posle.dnej, s.ves.posle.koef) == ("ubytok", 2, 0.5)
        assert s.ves.mnozhitel == [2.6, 2.2][i] and s.ves.tormoz is None and (ro.ili is not None) == (i == 0)
        if row["sem"] == "do":
            assert (ro.dobor.shag, ro.dobor.dolya) == (row["shag"], row["dolya"]) and ro.tolpa is None
        else:
            assert ro.tolpa.brat == row["brat"] and ro.dobor is None


@pytest.mark.parametrize("hid", IDS[6:])
def test_sborka_chleny(hid):
    """Сборка читается загрузчиком сборки; члены — AR01 (вес 1, следующий бар) и I06 (вес w, закрытие t) у каждой стратегии; AR01 загружен со всем своим."""
    w = tablicy()[hid]["w"]
    sb = sz.zagruzit(VAR / f"{hid}.json")
    assert isinstance(sb, sz.Sborka) and sb.id == hid and len(sz.hesh(sb)) == 64
    for sid in ("S1", "S2"):
        a, i = getattr(sb, sid)
        assert [(c.variant.id, c.strategiya, c.ves, c.ispolnenie) for c in (a, i)] == [
            ("AR01", sid, 1.0, "otkrytie_t1"), ("I06", sid, w, "zakrytie_t")]
        ar = getattr(a.variant, sid)
        assert ar.ves.posle is not None and ar.razryv_otkr.zapas_do_celi == 0.3 and ar.razryv_otkr.zapret_korotkih is not None
        assert ar.razryv_otkr.porog_storon is not None and ar.razryv_otkr.maks_signalov == 5
        assert getattr(i.variant, sid).tf_signala == "1d"
    assert (sb.S1[1].ves, sb.S2[1].ves) == (w, w)


def test_heshi_9_razlichny_i_otlichny_ot_baz():
    h = {g: sz.hesh(sz.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 9, sorted(h.items())
    for baza in ("AJ03", "AK12", "AL01", "AQ08", "AR01", "AR09", "AS01", "AT01", "AU01", "AU04", "AU07", "I06", "W02"):
        assert sz.hesh(sz.zagruzit(VAR / f"{baza}.json")) not in h.values()


def test_spisok_i_klyuchi_kartochki_kruga_44():
    k = json.loads((VAR / "KARTOCHKA_44.json").read_text(encoding="utf-8"))
    assert k == {"karta": 44, "varianty": IDS, "popytka_nachalo": 1257, "opredelenie": "s_dividendami", "shkala": "kalendarnaya",
                 "bez_luchshih_dnej": 3}
    assert sorted(p.stem for p in VAR.glob("AV[0-9][0-9].json")) == IDS
    assert not (set(IDS) & pozdnie_varianty())


def test_tolkovaniya_zapisany():
    t = TOLK.read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(441, 441 + len(nomera))) and len(nomera) >= 6
    for tema in ("dobor", "tolpa", "sborka", "ispolnenie", "otkrytie_t1", "zakrytie_t", "zapas_do_celi", "zapret_korotkih", "porog_storon", "обеих стратегий",
                 "mnozhitel", "AR01", "I06", "`razryv_dobor`", "`razryv_tolpa`", "`sborka_razryv_i06`", "`razryv_otkr`", "Р1–Р440", "1257", "K61", "K61b",
                 "AJ03", "bez_luchshih_dnej", "2,6", "2,2", "следующий бар", "≥ 2022 не читались", "W02", "217"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    ro = lambda sid, k, v: (lambda m: m[sid]["razryv_otkr"].__setitem__(k, v))
    top = lambda k, v: (lambda m: m.__setitem__(k, v))
    sb = lambda sid, n, k, v: (lambda m: m["sborka"][sid][n].__setitem__(k, v))
    cases = [
        ("AV01", ro("S1", "dobor", {"shag": 0.5, "dolya": 0.3}), ["S1"]), ("AV01", ro("S2", "dobor", {"shag": 0.25, "dolya": 0.5}), ["S2"]),
        ("AV01", lambda m: m["S1"]["razryv_otkr"].pop("dobor"), ["S1"]), ("AV01", ro("S2", "tolpa", {"brat": 1}), ["S2"]),
        ("AV02", ro("S1", "dobor", {"shag": 0.25, "dolya": 0.3}), ["S1"]), ("AV02", ro("S2", "dobor", {"shag": 1.0, "dolya": 0.3}), ["S2"]),
        ("AV03", ro("S1", "dobor", {"shag": 1.0, "dolya": 0.15}), ["S1"]), ("AV03", ro("S2", "dobor", {"shag": 0.75, "dolya": 0.3}), ["S2"]),
        ("AV04", ro("S1", "tolpa", {"brat": 2}), ["S1"]), ("AV04", ro("S2", "tolpa", {"brat": 3}), ["S2"]),
        ("AV04", lambda m: m["S2"]["razryv_otkr"].pop("tolpa"), ["S2"]), ("AV04", ro("S1", "dobor", {"shag": 0.5, "dolya": 0.3}), ["S1"]),
        ("AV05", ro("S1", "tolpa", {"brat": 1}), ["S1"]), ("AV05", ro("S2", "tolpa", {"brat": 5}), ["S2"]),
        ("AV06", ro("S1", "tolpa", {"brat": 2}), ["S1"]), ("AV06", ro("S2", "tolpa", {"brat": 3, "lishnee": 1}), ["S2"]),
        ("AV03", ro("S1", "zapas_do_celi", 0.2), ["S1"]), ("AV03", ro("S2", "maks_signalov", 7), ["S2"]),
        ("AV06", ro("S1", "porog_storon", {"dlinnye": 2.0, "korotkie": 2.0}), ["S1"]), ("AV06", ro("S2", "zapret_korotkih", False), ["S2"]),
        ("AV04", ro("S1", "ili", None), ["S1"]),
        ("AV04", lambda m: m["S1"].__setitem__("napravleniya", "dlinnye"), ["S1"]),
        ("AV03", lambda m: m["S2"]["ves"].__setitem__("mnozhitel", 2.5), ["S2"]),
        ("AV03", lambda m: m["S1"]["ves"].__setitem__("posle", {"ishod": "ubytok", "dnej": 3, "koef": 0.5}), ["S1"]),
        ("AV03", lambda m: m["S1"]["ves"].__setitem__("tormoz", {"prosadka": 1.0, "koef": 0.5}), ["S1"]),
        ("AV06", top("den", "fajl"), ["den"]), ("AV06", top("dividendy", False), ["dividendy"]),
        ("AV01", top("semejstvo", "razryv_tolpa"), ["semejstvo"]), ("AV04", top("semejstvo", "razryv_dobor"), ["semejstvo"]),
        ("AV07", top("semejstvo", "sborka_43"), ["semejstvo"]), ("AV07", top("ogovorka", OGOV["do"]), ["ogovorka"]),
        ("AV01", top("id", "AV02"), ["id"]), ("AV01", top("lishnee", 1), ["lishnee"]),
        ("AV07", sb("S1", 1, "ves", 0.5), ["S1"]), ("AV08", sb("S2", 1, "ves", 0.25), ["S2"]), ("AV09", sb("S1", 1, "ves", 2.0), ["S1"]),
        ("AV07", sb("S1", 0, "ves", 2.6), ["S1"]), ("AV08", sb("S2", 0, "ves", 0.5), ["S2"]),
        ("AV07", sb("S1", 0, "ispolnenie", "zakrytie_t"), ["S1"]), ("AV08", sb("S2", 1, "ispolnenie", "otkrytie_t1"), ["S2"]),
        ("AV09", lambda m: m["sborka"]["S1"][1].pop("ispolnenie"), ["S1"]), ("AV09", lambda m: m["sborka"]["S2"][0].pop("ispolnenie"), ["S2"]),
        ("AV07", sb("S1", 0, "variant", "AU01"), ["S1"]), ("AV08", sb("S2", 1, "variant", "I05"), ["S2"]),
        ("AV08", sb("S1", 1, "strategiya", "S2"), ["S1"]), ("AV09", sb("S2", 0, "strategiya", "S1"), ["S2"]),
        ("AV07", lambda m: m["sborka"]["S2"].pop(), ["S2"]), ("AV08", lambda m: m["sborka"]["S1"].reverse(), ["S1"]),
        ("AV09", lambda m: m["sborka"]["S1"].append({"variant": "J20", "strategiya": "S1", "ves": 1.0}), ["S1"]),
        ("AV07", lambda m: m.__setitem__("dividendy", True), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    for a, b in (("AV01", "AV02"), ("AV01", "AV03"), ("AV04", "AV05"), ("AV04", "AV06"), ("AV07", "AV08"), ("AV07", "AV09"), ("AV03", "AV06"), ("AV01", "AV07")):
        assert sverit(a, zag(b), rows) != []
