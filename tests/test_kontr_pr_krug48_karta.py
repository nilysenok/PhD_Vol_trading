"""K15-48, круг 48: AZ01 = J22 с `vhod.porog` 2,25; сборки AZ02–AZ10 = таблица `KARTOCHKA_48.md`; загрузчик читает все десять.
Ожидание строится из текста карточки, не из JSON. Счёта нет. Мутанты: подмена порога, веса k, веса члена, исполнения, состава, семейства."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import sborka_zagruzka as sz

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_48.md"
TOLK = DOC / "KRUG_48_opredeleniya.md"
VAR = DOC / "varianty"
SBORKI = [f"AZ{i:02d}" for i in range(2, 11)]
VSE = ["AZ01"] + SBORKI
SLUZH = {"id", "opisanie", "semejstvo", "ogovorka", "sborka"}


def chislo(s):
    return float(s.replace(",", "."))


def tekst_karty():
    return KARTA.read_text(encoding="utf-8")


def sostavy():
    """{id: (семейство, [(вариант, вес, исполнение)])} — из таблицы сборок: AR01 вес k `otkrytie_t1`; члены — `zakrytie_t`."""
    r = {}
    for ln in tekst_karty().split("\n"):
        if not re.match(r"^\| AZ\d\d \|", ln):
            continue
        k = [c.strip() for c in ln.strip().strip("|").split("|")]
        sem = k[1].strip("`")
        chl = [("AR01", chislo(k[2]), "otkrytie_t1")]
        for ves, g in re.findall(r"([\d,]+) · (\w+)", k[3]):
            chl.append((g, chislo(ves), "zakrytie_t"))
        r[k[0]] = (sem, chl)
    return r


def porog_azo1():
    m = re.search(r"\*\*AZ01\*\* — J22 с `vhod\.porog` ([\d,]+)", tekst_karty())
    assert m
    return chislo(m.group(1))


def zag(hid):
    return json.loads((VAR / f"{hid}.json").read_text(encoding="utf-8"))


def sverit_chlen(j):
    ozhid = copy.deepcopy(zag("J22"))
    ozhid["id"] = "AZ01"
    for s in ("S1", "S2"):
        ozhid[s]["vhod"]["porog"] = porog_azo1()
    bad = [k for k in ("S1", "S2", "dividendy", "den") if j.get(k) != ozhid[k]]
    if j.get("id") != "AZ01":
        bad.append("id")
    if j.get("semejstvo") != "indeks":
        bad.append("semejstvo")
    if "KARTOCHKA_48" not in j.get("opisanie", "") or "AZ01" not in j.get("opisanie", ""):
        bad.append("opisanie")
    if set(j) != set(ozhid):
        bad.append("lishnee")
    return bad


def sverit_sborku(hid, j, rows):
    sem, chl = rows[hid]
    bad = []
    if j.get("id") != hid:
        bad.append("id")
    if j.get("semejstvo") != sem:
        bad.append("semejstvo")
    if "KARTOCHKA_48" not in j.get("opisanie", "") or hid not in j.get("opisanie", ""):
        bad.append("opisanie")
    if set(j) != SLUZH:
        bad.append("lishnee")
    for sid in ("S1", "S2"):
        ozhid = [{"variant": g, "strategiya": sid, "ves": w, "ispolnenie": e} for g, w, e in chl]
        if j.get("sborka", {}).get(sid) != ozhid:
            bad.append(sid)
    return bad


def test_tablica_karty():
    r = sostavy()
    assert sorted(r) == SBORKI and porog_azo1() == 2.25
    assert r["AZ02"] == ("sborka_silnyj_ves", [("AR01", 1.0, "otkrytie_t1"), ("AY06", 0.7, "zakrytie_t")])
    assert r["AZ06"] == ("sborka_dva_urovnya", [("AR01", 1.0, "otkrytie_t1"), ("J22", 0.2, "zakrytie_t"), ("AY06", 0.7, "zakrytie_t")])
    assert r["AZ07"][1][1] == ("AZ01", 0.7, "zakrytie_t")
    assert r["AZ09"][1][0] == ("AR01", 1.12, "otkrytie_t1") and r["AZ08"][1][0][1] == 1.06 and r["AZ10"][1][1][1] == 1.0
    t = tekst_karty()
    assert "Попытки № 1335–1354 (10 вариантов × 2 столбца)" in t and '"bez_luchshih_dnej": 3' in t and "`popytka_nachalo` 1335" in t


def test_azo1_raven_j22_plus_porog():
    assert sverit_chlen(zag("AZ01")) == []
    j22 = zag("J22")
    for s in ("S1", "S2"):
        a, b = copy.deepcopy(zag("AZ01")[s]), copy.deepcopy(j22[s])
        assert a["vhod"]["porog"] == 2.25 and b["vhod"]["porog"] == 2.0
        a["vhod"].pop("porog"), b["vhod"].pop("porog")
        assert a == b, s


@pytest.mark.parametrize("hid", SBORKI)
def test_sborka_ravna_tablice(hid):
    assert sverit_sborku(hid, zag(hid), sostavy()) == [], hid


@pytest.mark.parametrize("hid", SBORKI)
def test_zagruzchik_chitaet_i_chlen(hid):
    sem, rows = sostavy()[hid]
    sb = sz.zagruzit(VAR / f"{hid}.json")
    assert isinstance(sb, sz.Sborka) and sb.id == hid and len(sz.hesh(sb)) == 64
    for sid in ("S1", "S2"):
        assert [(c.variant.id, c.strategiya, c.ves, c.ispolnenie) for c in getattr(sb, sid)] == [(g, sid, w, e) for g, w, e in rows]
    for g, _, _ in rows:
        assert (VAR / f"{g}.json").exists()


def test_heshi_razlichny():
    h = {g: sz.hesh(sz.zagruzit(VAR / f"{g}.json")) for g in VSE}
    assert len(set(h.values())) == 10, sorted(h.items())
    hj = {g: sz.hesh_json(VAR / f"{g}.json") for g in VSE}
    assert len(set(hj.values())) == 10
    for baza in ("J22", "AY06", "AY12"):
        assert sz.hesh(sz.zagruzit(VAR / f"{baza}.json")) not in h.values()


def test_spisok_karty_desyat():
    spisok = json.loads((VAR / "KARTOCHKA_48.json").read_text(encoding="utf-8"))
    assert spisok == {"karta": 48, "varianty": VSE, "popytka_nachalo": 1335,
                      "opredelenie": "s_dividendami", "shkala": "kalendarnaya", "bez_luchshih_dnej": 3}
    for hid in spisok["varianty"]:
        assert sz.hesh_json(VAR / f"{hid}.json")


def test_tolkovaniya_zapisany():
    t = TOLK.read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(467, 467 + len(nomera))) and len(nomera) >= 6
    for tema in ("`vhod.porog`", "`sborka_silnyj_ves`", "`sborka_dva_urovnya`", "`sborka_ves_razryva`", "AZ01.json` … `AZ10.json",
                 "`KARTOCHKA_48.json`", "Р1–Р466", "1335", "K61b", "AY12", "`zakrytie_t`", "`otkrytie_t1`", "≥ 2022 не читались", "kand.py"):
        assert tema in t, tema


def test_myutanty_pojmany():
    rows = sostavy()
    m = copy.deepcopy(zag("AZ01"))
    m["S1"]["vhod"]["porog"] = 2.0
    assert sverit_chlen(m) == ["S1"]
    m = copy.deepcopy(zag("AZ01"))
    m["S2"]["vhod"]["porog"] = 2.5
    assert sverit_chlen(m) == ["S2"]
    m = copy.deepcopy(zag("AZ01"))
    m["S2"]["napravleniya"] = "korotkie"
    assert sverit_chlen(m) == ["S2"]
    sb = lambda sid, n, k, v: (lambda x: x["sborka"][sid][n].__setitem__(k, v))
    top = lambda k, v: (lambda x: x.__setitem__(k, v))
    cases = [
        ("AZ02", sb("S1", 1, "ves", 1.0), ["S1"]), ("AZ03", sb("S2", 1, "ves", 1.4), ["S2"]),
        ("AZ08", sb("S1", 0, "ves", 1.0), ["S1"]), ("AZ09", sb("S2", 0, "ves", 1.06), ["S2"]),
        ("AZ05", sb("S1", 1, "ves", 0.2), ["S1"]), ("AZ07", sb("S1", 1, "variant", "AY06"), ["S1"]),
        ("AZ04", sb("S2", 1, "ispolnenie", "otkrytie_t1"), ["S2"]), ("AZ10", sb("S1", 0, "ispolnenie", "zakrytie_t"), ["S1"]),
        ("AZ06", lambda x: x["sborka"]["S2"].pop(1), ["S2"]), ("AZ02", sb("S1", 1, "strategiya", "S2"), ["S1"]),
        ("AZ02", top("semejstvo", "sborka_ves_razryva"), ["semejstvo"]), ("AZ09", top("semejstvo", "sborka_silnyj_ves"), ["semejstvo"]),
        ("AZ03", top("id", "AZ04"), ["id"]), ("AZ05", top("dividendy", True), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit_sborku(hid, m, rows) == []
        mut(m)
        assert sverit_sborku(hid, m, rows) == want, (hid, want)
