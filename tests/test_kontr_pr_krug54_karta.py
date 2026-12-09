"""K15-54, круг 54: члены BF01, BF02 = BE03 с единственным изменением `razryv_otkr.vyhod_vremya` (13:00; 14:00) у S1 и S2;
сборки BF03–BF12 = таблица `KARTOCHKA_54.md`; загрузчик читает все двенадцать. Ожидание строится из текста карточки, не из JSON. Счёта нет.
Мутанты: подмена времени, веса, исполнения, состава, стратегии, семейства."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import sborka_zagruzka as sz, variant as vr

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_54.md"
TOLK = DOC / "KRUG_54_opredeleniya.md"
VAR = DOC / "varianty"
CHLENY = ["BF01", "BF02"]
SBORKI = [f"BF{n:02d}" for n in range(3, 13)]
VSE = CHLENY + SBORKI
RAZRYV = {"AR01", "BE03", "BF01", "BF02"}
SLUZH = {"id", "opisanie", "semejstvo", "ogovorka", "sborka"}


def chislo(s):
    return float(s.replace(",", "."))


def tekst_karty():
    return KARTA.read_text(encoding="utf-8")


def strok_tablicy(hid):
    for ln in tekst_karty().split("\n"):
        if re.match(rf"^\| {hid} \|", ln):
            return [c.strip() for c in ln.strip().strip("|").split("|")]
    raise AssertionError(hid)


def zag(hid):
    return json.loads((VAR / f"{hid}.json").read_text(encoding="utf-8"))


def ispolnenie(variant_id):
    return "otkrytie_t1" if variant_id in RAZRYV else "zakrytie_t"


def pary(cell, sid):
    """«0,2 · J22 + 0,7 · AY06» → [(вариант, стратегия, вес, исполнение)]."""
    return [(g, sid, chislo(w), ispolnenie(g)) for w, g in re.findall(r"([\d,]+) · (\w+)", cell)]


def sostav_yachejki(cell, sid):
    """Состав стратегии sid из ячейки: «BFnn, форма А|Б»; «BE03 + 1,4 · AY06»; «1,07 · BE03 + …»."""
    m = re.fullmatch(r"(B[EF]\d\d), форма ([АБ])", cell)
    if m:
        return [(m.group(1), sid, 1.0, "otkrytie_t1")] + (pary("0,2 · J22 + 0,7 · AY06", sid) if m.group(2) == "А" else pary("1,4 · AY06", sid))
    m = re.fullmatch(r"(B[EF]\d\d) \+ ([\d,]+ · \w+)", cell)
    if m:
        return [(m.group(1), sid, 1.0, "otkrytie_t1")] + pary(m.group(2), sid)
    p = pary(cell, sid)
    assert p, cell
    return p


def sostav(hid, sid):
    k = strok_tablicy(hid)
    cell = re.sub(r" \(то же, что \w+\)$", "", k[2])
    return k[1].strip("`"), sostav_yachejki(cell, sid)


def ozhidaemyj_chlen(hid):
    """BE03 + изменение, названное в строке таблицы карточки."""
    t = re.search(r"vyhod_vremya` — (\d\d:\d\d)", strok_tablicy(hid)[1]).group(1)
    j = copy.deepcopy(zag("BE03"))
    j["id"] = hid
    for s in ("S1", "S2"):
        j[s]["razryv_otkr"]["vyhod_vremya"] = t
    return j


def sverit_chlen(hid, j):
    ozhid = ozhidaemyj_chlen(hid)
    bad = [k for k in ("S1", "S2", "dividendy", "den") if j.get(k) != ozhid[k]]
    if j.get("id") != hid:
        bad.append("id")
    if j.get("semejstvo") != "razryv_otkr":
        bad.append("semejstvo")
    if "KARTOCHKA_54" not in j.get("opisanie", "") or hid not in j.get("opisanie", ""):
        bad.append("opisanie")
    if set(j) != set(ozhid):
        bad.append("lishnee")
    return bad


def sverit_sborku(hid, j):
    bad = []
    if j.get("id") != hid:
        bad.append("id")
    if j.get("semejstvo") != sostav(hid, "S1")[0]:
        bad.append("semejstvo")
    if "KARTOCHKA_54" not in j.get("opisanie", "") or hid not in j.get("opisanie", ""):
        bad.append("opisanie")
    if set(j) != SLUZH:
        bad.append("lishnee")
    for sid in ("S1", "S2"):
        ozhid = [{"variant": g, "strategiya": st, "ves": w, "ispolnenie": e} for g, st, w, e in sostav(hid, sid)[1]]
        if j.get("sborka", {}).get(sid) != ozhid:
            bad.append(sid)
    return bad


def test_tablica_karty():
    assert "13:00" in strok_tablicy("BF01")[1] and "14:00" in strok_tablicy("BF02")[1]
    assert sostav("BF03", "S1")[1] == [("BF01", "S1", 1.0, "otkrytie_t1"), ("J22", "S1", 0.2, "zakrytie_t"), ("AY06", "S1", 0.7, "zakrytie_t")]
    assert sostav("BF06", "S2")[1] == [("BF02", "S2", 1.0, "otkrytie_t1"), ("AY06", "S2", 1.4, "zakrytie_t")]
    assert sostav("BF07", "S1")[1] == [("BE03", "S1", 1.07, "otkrytie_t1"), ("AY06", "S1", 1.4, "zakrytie_t")]
    assert sostav("BF08", "S2")[1][0] == ("BE03", "S2", 1.12, "otkrytie_t1")
    assert sostav("BF09", "S1")[1] == [("BE03", "S1", 1.07, "otkrytie_t1"), ("J22", "S1", 0.2, "zakrytie_t"), ("AY06", "S1", 0.7, "zakrytie_t")]
    assert [sostav(h, "S1")[1][1][2] for h in ("BF10", "BF11", "BF12")] == [1.4, 1.8, 2.2]
    assert [sostav(h, "S1")[0] for h in SBORKI] == ["sborka_vremya_ran"] * 4 + ["sborka_vremya_ves"] * 3 + ["sborka_vremya_chlen"] * 3
    t = tekst_karty()
    assert "Попытки № 1461–1484 (12 вариантов × 2 столбца)" in t and '"bez_luchshih_dnej": 3' in t and "`popytka_nachalo` 1461" in t


@pytest.mark.parametrize("hid", CHLENY)
def test_chlen_raven_be03_plyus_vremya(hid):
    assert sverit_chlen(hid, zag(hid)) == []
    o, j = zag("BE03"), zag(hid)
    chuzhoe = [(s, k) for s in ("S1", "S2") for k in j[s] if j[s][k] != o[s][k]]
    assert chuzhoe == [("S1", "razryv_otkr"), ("S2", "razryv_otkr")]
    for s in ("S1", "S2"):
        r, ro = j[s]["razryv_otkr"], o[s]["razryv_otkr"]
        assert [k for k in r if r[k] != ro[k]] == ["vyhod_vremya"] and set(r) == set(ro)
        assert r["vyhod_vremya"] == {"BF01": "13:00", "BF02": "14:00"}[hid]


@pytest.mark.parametrize("hid", CHLENY)
def test_zagruzchik_chitaet_chlen(hid):
    v = vr.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid
    assert v.S1.razryv_otkr.vyhod_vremya == v.S2.razryv_otkr.vyhod_vremya == {"BF01": "13:00", "BF02": "14:00"}[hid]


@pytest.mark.parametrize("hid", SBORKI)
def test_sborka_ravna_tablice(hid):
    assert sverit_sborku(hid, zag(hid)) == [], hid


def test_sborka_bf10_po_sostavu_ravna_be08():
    assert zag("BF10")["sborka"] == zag("BE08")["sborka"] and zag("BF10")["id"] != zag("BE08")["id"]


@pytest.mark.parametrize("hid", SBORKI)
def test_zagruzchik_chitaet_sborku(hid):
    sb = sz.zagruzit(VAR / f"{hid}.json")
    assert isinstance(sb, sz.Sborka) and sb.id == hid and len(sz.hesh(sb)) == 64
    for sid in ("S1", "S2"):
        ozhid = [(g, st, w, e) for g, st, w, e in sostav(hid, sid)[1]]
        assert [(c.variant.id, c.strategiya, c.ves, c.ispolnenie) for c in getattr(sb, sid)] == ozhid
        for g, *_ in ozhid:
            assert (VAR / f"{g}.json").exists()


def test_heshi_razlichny():
    h = {g: sz.hesh(sz.zagruzit(VAR / f"{g}.json")) for g in SBORKI}
    assert len(set(h.values())) == 10, sorted(h.items())
    hj = {g: sz.hesh_json(VAR / f"{g}.json") for g in VSE}
    assert len(set(hj.values())) == 12
    # BF10 = BE08 по составу, замок различает
    assert sz.hesh_json(VAR / "BF10.json") != sz.hesh_json(VAR / "BE08.json")
    assert h["BF10"] != sz.hesh(sz.zagruzit(VAR / "BE08.json"))
    for baza in ("BE03", "BE07", "BE08", "AY06"):
        assert sz.hesh_json(VAR / f"{baza}.json") not in hj.values()


def test_spisok_karty_dvenadcat():
    spisok = json.loads((VAR / "KARTOCHKA_54.json").read_text(encoding="utf-8"))
    assert spisok == {"karta": 54, "varianty": VSE, "popytka_nachalo": 1461, "opredelenie": "s_dividendami", "shkala": "kalendarnaya", "bez_luchshih_dnej": 3}
    assert 1461 + 2 * len(VSE) - 1 == 1484


def test_tolkovaniya_nazyvayut_vse():
    t = TOLK.read_text(encoding="utf-8")
    assert "Р502" in t and "13:00" in t and "BE08" in t and "BF10" in t
    for hid in VSE:
        assert hid in t


# --- мутанты: сверка обязана заметить подмену ---
def mut_chlen(hid, f):
    j = zag(hid)
    f(j)
    return sverit_chlen(hid, j)


def mut_sborka(hid, f):
    j = zag(hid)
    f(j)
    return sverit_sborku(hid, j)


@pytest.mark.parametrize("hid,f", [
    ("BF01", lambda j: j["S1"]["razryv_otkr"].update(vyhod_vremya="14:00")),
    ("BF01", lambda j: j["S2"]["razryv_otkr"].update(vyhod_vremya="15:00")),
    ("BF02", lambda j: j["S2"]["razryv_otkr"].update(vyhod_vremya=None)),
    ("BF02", lambda j: j["S1"]["razryv_otkr"].update(cel=0.6)),
    ("BF02", lambda j: j["S2"]["razryv_otkr"].update(zapas_do_celi=0.2)),
    ("BF01", lambda j: j.update(semejstvo="sborka")),
])
def test_mutant_chlena_lovitsya(hid, f):
    assert mut_chlen(hid, f) != []


@pytest.mark.parametrize("hid,f", [
    ("BF03", lambda j: j["sborka"]["S1"][0].update(variant="BF02")),
    ("BF04", lambda j: j["sborka"]["S2"][1].update(ves=0.7)),
    ("BF05", lambda j: j["sborka"]["S1"][0].update(ispolnenie="zakrytie_t")),
    ("BF06", lambda j: j["sborka"]["S2"].pop()),
    ("BF07", lambda j: j["sborka"]["S1"][0].update(ves=1.0)),
    ("BF08", lambda j: j["sborka"]["S2"][0].update(ves=1.07)),
    ("BF09", lambda j: j["sborka"]["S2"][1].update(variant="AY06")),
    ("BF10", lambda j: j["sborka"]["S1"][1].update(strategiya="S2")),
    ("BF11", lambda j: j["sborka"]["S1"][1].update(ves=1.4)),
    ("BF12", lambda j: j["sborka"]["S2"][1].update(ves=2.0)),
    ("BF12", lambda j: j.update(semejstvo="sborka_vremya_ves")),
])
def test_mutant_sborki_lovitsya(hid, f):
    assert mut_sborka(hid, f) != []
