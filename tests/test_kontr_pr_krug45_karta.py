"""K15-45, круг 45: 9 карточек-сборок `varianty/AW01.json … AW09.json` равны таблицам `KARTOCHKA_45.md`; все читаются загрузчиком сборки
(K29, K61, K61b: ключ члена `ispolnenie`; AH04 — внутридневной блок `shok` рядом с AR01 и дневным I06).
Ожидание строится из текста карточки (разбор трёх таблиц: члены, веса), не из JSON; веса AW04–AW06 — сумма из текста, делённая на три.
Счёта нет: только загрузчики и хэши. Мутанты: подмена члена, веса, исполнения, стратегии, семейства, состава S2 — ловятся."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import sborka_zagruzka as sz

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_45.md"
TOLK = DOC / "KRUG_45_opredeleniya.md"
VAR = DOC / "varianty"
IDS = [f"AW{i:02d}" for i in range(1, 10)]
SEM = ["sborka_razryv_indeks"] * 3 + ["sborka_razryv_tri"] * 3 + ["sborka_razryv_shok"] * 3
ISP = {"AR01": "otkrytie_t1", "AH04": "otkrytie_t1", "I06": "zakrytie_t", "I09": "zakrytie_t", "J22": "zakrytie_t"}
SLUZH = {"id", "opisanie", "semejstvo", "ogovorka", "sborka"}


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", "."))


def chleny_iz_teksta(tekst):
    """'AR01 + 0,25 · I06 + 0,1 · AH04' -> [(id, ves)]; '(I06 + I09 + J22) · 0,0833 (в сумме 0,25)' -> по сумме / 3."""
    m = re.fullmatch(r"\((\w+) \+ (\w+) \+ (\w+)\) · [\d,]+ \(в сумме ([\d,]+)\)", tekst)
    if m:
        return [(g, chislo(m.group(4)) / 3) for g in m.groups()[:3]]
    r = []
    for t in tekst.split(" + "):
        w, _, g = t.rpartition(" · ")
        r.append((g, chislo(w) if w else 1.0))
    return r


def tablicy():
    """{id: {'S1': [(id, ves)], 'S2': [...]}} — из таблиц карточки (AR01 вес 1 добавляется; у AW01–AW06 S1 = S2)."""
    t = KARTA.read_text(encoding="utf-8")
    a = t.split("### Другой член семейства индекса")[1].split("### Среднее трёх членов")[0]
    b = t.split("### Среднее трёх членов")[1].split("### Третий ряд у S1")[0]
    c = t.split("### Третий ряд у S1")[1].split("\nВеса в JSON")[0]
    r = {}
    for blk in (a, b):
        for ln in blk.split("\n"):
            if re.match(r"^\| AW\d\d \|", ln):
                k = kletki(ln)
                assert len(k) == 2, k
                chl = [("AR01", 1.0)] + chleny_iz_teksta(k[1])
                r[k[0]] = {"S1": chl, "S2": list(chl)}
    for ln in c.split("\n"):
        if re.match(r"^\| AW\d\d \|", ln):
            k = kletki(ln)
            assert len(k) == 3 and k[2] == "как AV07", k
            r[k[0]] = {"S1": chleny_iz_teksta(k[1]), "S2": chleny_iz_teksta("AR01 + 0,25 · I06")}
    return r


def zag(hid):
    return json.loads((VAR / f"{hid}.json").read_text(encoding="utf-8"))


def spisok(pary, sid):
    return [{"variant": g, "strategiya": sid, "ves": w, "ispolnenie": ISP[g]} for g, w in pary]


def sverit(hid, j, rows):
    """Список расхождений карточки j с ожиданием из таблицы. Пусто — равна."""
    bad = []
    if j.get("id") != hid:
        bad.append("id")
    if j.get("semejstvo") != SEM[IDS.index(hid)]:
        bad.append("semejstvo")
    if not isinstance(j.get("ogovorka"), str) or "KARTOCHKA_45" not in j["ogovorka"]:
        bad.append("ogovorka")
    op = j.get("opisanie", "")
    if hid not in op or SEM[IDS.index(hid)] not in op or "KARTOCHKA_45" not in op:
        bad.append("opisanie")
    if set(j) != SLUZH:
        bad.append("lishnee")
    if set(j.get("sborka", {})) != {"S1", "S2"}:
        bad.append("sborka")
    for sid in ("S1", "S2"):
        if j.get("sborka", {}).get(sid) != spisok(rows[hid][sid], sid):
            bad.append(sid)
    return bad


def pozdnie_varianty():
    return {h for f in VAR.glob("KARTOCHKA_*.json") if int(f.stem.split("_")[1]) > 45
            for h in json.loads(f.read_text(encoding="utf-8"))["varianty"]}


def test_tablicy_9_strok_i_vesa():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = KARTA.read_text(encoding="utf-8")
    assert "Попытки № 1275–1292 (9 вариантов × 2 столбца исполнения" in t and '"bez_luchshih_dnej": 3' in t and "`popytka_nachalo` 1275" in t
    assert rows["AW01"]["S1"] == [("AR01", 1.0), ("J22", 0.25)] and rows["AW02"]["S2"] == [("AR01", 1.0), ("I09", 0.25)]
    assert rows["AW03"]["S1"] == [("AR01", 1.0), ("I06", 0.125), ("J22", 0.125)]
    for h, s in (("AW04", 0.25), ("AW05", 0.35), ("AW06", 0.5)):
        assert [g for g, _ in rows[h]["S1"]] == ["AR01", "I06", "I09", "J22"] and rows[h]["S1"][1][1] == s / 3
        assert abs(sum(w for _, w in rows[h]["S1"][1:]) - s) < 1e-12
    for h, w in (("AW07", 0.1), ("AW08", 0.2), ("AW09", 0.3)):
        assert rows[h]["S1"] == [("AR01", 1.0), ("I06", 0.25), ("AH04", w)] and rows[h]["S2"] == [("AR01", 1.0), ("I06", 0.25)]


@pytest.mark.parametrize("hid", IDS)
def test_aw_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


def test_ves_polnaya_tochnost():
    """Дроби записаны числом `float` без округления (0,25 / 3 и т. д.)."""
    for h, s in (("AW04", 0.25), ("AW05", 0.35), ("AW06", 0.5)):
        assert [e["ves"] for e in zag(h)["sborka"]["S1"][1:]] == [s / 3] * 3


def test_s2_aw07_aw09_ravno_s2_av07():
    av = zag("AV07")["sborka"]["S2"]
    for h in IDS[6:]:
        assert zag(h)["sborka"]["S2"] == av and len(zag(h)["sborka"]["S1"]) == 3


@pytest.mark.parametrize("hid", IDS)
def test_zagruzchik_sborki_chitaet(hid):
    """Сборка из 2, 3 и 4 членов; AH04 только у S1 (внутридневной `shok` рядом с AR01 и дневным); члены существуют."""
    rows = tablicy()[hid]
    sb = sz.zagruzit(VAR / f"{hid}.json")
    assert isinstance(sb, sz.Sborka) and sb.id == hid and len(sz.hesh(sb)) == 64
    for sid in ("S1", "S2"):
        chl = getattr(sb, sid)
        assert [(c.variant.id, c.strategiya, c.ves, c.ispolnenie) for c in chl] == [(g, sid, w, ISP[g]) for g, w in rows[sid]]
        for g, _ in rows[sid]:
            assert (VAR / f"{g}.json").exists()
    assert ("AH04" in [c.variant.id for c in sb.S1], "AH04" in [c.variant.id for c in sb.S2]) == (hid in IDS[6:], False)
    assert len(sb.S1) == {0: 2, 1: 2, 2: 3, 3: 4, 4: 4, 5: 4, 6: 3, 7: 3, 8: 3}[IDS.index(hid)]


def test_heshi_9_razlichny_i_otlichny_ot_baz():
    h = {g: sz.hesh(sz.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 9, sorted(h.items())
    hj = {g: sz.hesh_json(VAR / f"{g}.json") for g in IDS}
    assert len(set(hj.values())) == 9
    for baza in ("AR01", "AV07", "AV08", "AV09", "I06", "W02"):
        assert sz.hesh(sz.zagruzit(VAR / f"{baza}.json")) not in h.values()


def test_spisok_i_klyuchi_kartochki_kruga_45():
    k = json.loads((VAR / "KARTOCHKA_45.json").read_text(encoding="utf-8"))
    assert k == {"karta": 45, "varianty": IDS, "popytka_nachalo": 1275, "opredelenie": "s_dividendami", "shkala": "kalendarnaya",
                 "bez_luchshih_dnej": 3}
    assert sorted(p.stem for p in VAR.glob("AW[0-9][0-9].json")) == IDS
    assert not (set(IDS) & pozdnie_varianty())


def test_tolkovaniya_zapisany():
    t = TOLK.read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(448, 448 + len(nomera))) and len(nomera) >= 6
    for tema in ("sborka", "ispolnenie", "otkrytie_t1", "zakrytie_t", "AH04", "AR01", "I06", "I09", "J22", "AV07", "`sborka_razryv_indeks`",
                 "`sborka_razryv_tri`", "`sborka_razryv_shok`", "Р1–Р447", "1275", "K61b", "bez_luchshih_dnej", "0.25 / 3", "0.35 / 3", "0.5 / 3",
                 "≥ 2022 не читались", "следующий бар", "kand.py"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    top = lambda k, v: (lambda m: m.__setitem__(k, v))
    sb = lambda sid, n, k, v: (lambda m: m["sborka"][sid][n].__setitem__(k, v))
    cases = [
        ("AW01", sb("S1", 1, "variant", "I06"), ["S1"]), ("AW01", sb("S2", 1, "ves", 0.5), ["S2"]), ("AW02", sb("S1", 1, "variant", "J22"), ["S1"]),
        ("AW02", sb("S2", 0, "ves", 2.0), ["S2"]), ("AW03", sb("S1", 2, "ves", 0.25), ["S1"]), ("AW03", lambda m: m["sborka"]["S2"].pop(), ["S2"]),
        ("AW04", sb("S1", 1, "ves", 0.0833), ["S1"]), ("AW05", sb("S2", 3, "ves", 0.1167), ["S2"]), ("AW06", sb("S1", 2, "variant", "I06"), ["S1"]),
        ("AW04", lambda m: m["sborka"]["S1"].pop(3), ["S1"]), ("AW05", lambda m: m["sborka"]["S2"].reverse(), ["S2"]),
        ("AW07", sb("S1", 2, "ves", 0.2), ["S1"]), ("AW08", sb("S1", 2, "ispolnenie", "zakrytie_t"), ["S1"]),
        ("AW09", sb("S1", 0, "ispolnenie", "zakrytie_t"), ["S1"]), ("AW07", sb("S1", 1, "ispolnenie", "otkrytie_t1"), ["S1"]),
        ("AW07", lambda m: m["sborka"]["S1"][2].pop("ispolnenie"), ["S1"]), ("AW09", sb("S1", 2, "strategiya", "S2"), ["S1"]),
        ("AW07", lambda m: m["sborka"]["S2"].append({"variant": "AH04", "strategiya": "S2", "ves": 0.1, "ispolnenie": "otkrytie_t1"}), ["S2"]),
        ("AW08", lambda m: m["sborka"]["S1"].pop(2), ["S1"]), ("AW09", sb("S2", 1, "ves", 0.5), ["S2"]),
        ("AW01", top("semejstvo", "sborka_razryv_tri"), ["semejstvo"]), ("AW07", top("semejstvo", "sborka_razryv_i06"), ["semejstvo"]),
        ("AW01", top("id", "AW02"), ["id"]), ("AW01", top("lishnee", 1), ["lishnee"]), ("AW01", top("dividendy", True), ["lishnee"]),
        ("AW03", top("ogovorka", "x"), ["ogovorka"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    for a, b in (("AW01", "AW02"), ("AW04", "AW05"), ("AW07", "AW08"), ("AW07", "AW09"), ("AW01", "AW03"), ("AW03", "AW06")):
        assert sverit(a, zag(b), rows) != []
