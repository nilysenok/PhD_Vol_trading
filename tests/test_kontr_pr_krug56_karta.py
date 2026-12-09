"""K15-56, круг 56: двенадцать сборок BH01–BH12 = таблица `KARTOCHKA_56.md`; загрузчик читает все двенадцать.
Ожидание строится из текста карточки, не из JSON. Счёта нет. Мутанты: подмена веса, исполнения, состава, стратегии, семейства."""
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import sborka_zagruzka as sz

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_56.md"
TOLK = DOC / "KRUG_56_opredeleniya.md"
VAR = DOC / "varianty"
VSE = [f"BH{n:02d}" for n in range(1, 13)]
RAZRYV = {"BF02"}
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


def sostav(hid, sid):
    """(семейство, [(вариант, стратегия, вес, исполнение)]) из строки таблицы карточки."""
    k = strok_tablicy(hid)
    out = []
    for chast in k[2].split(" + "):
        w, g = re.fullmatch(r"([\d,]+) · (\w+)", chast.strip()).groups()
        out.append((g, sid, chislo(w), "otkrytie_t1" if g in RAZRYV else "zakrytie_t"))
    return k[1].strip("`"), out


def sverit_sborku(hid, j):
    bad = []
    if j.get("id") != hid:
        bad.append("id")
    if j.get("semejstvo") != sostav(hid, "S1")[0]:
        bad.append("semejstvo")
    if "KARTOCHKA_56" not in j.get("opisanie", "") or hid not in j.get("opisanie", ""):
        bad.append("opisanie")
    if set(j) != SLUZH:
        bad.append("lishnee")
    for sid in ("S1", "S2"):
        ozhid = [{"variant": g, "strategiya": st, "ves": w, "ispolnenie": e} for g, st, w, e in sostav(hid, sid)[1]]
        if j.get("sborka", {}).get(sid) != ozhid:
            bad.append(sid)
    return bad


def test_tablica_karty():
    assert sostav("BH01", "S1")[1] == [("BF02", "S1", 1.15, "otkrytie_t1"), ("AY06", "S1", 1.4, "zakrytie_t")]
    assert sostav("BH04", "S2")[1] == [("BF02", "S2", 1.2, "otkrytie_t1"), ("J22", "S2", 0.1, "zakrytie_t"), ("AY06", "S2", 1.0, "zakrytie_t")]
    assert [g for g, *_ in sostav("BH05", "S1")[1]] == ["BF02", "AY06"]
    assert sostav("BH06", "S1")[1][0] == ("BF02", "S1", 1.25, "otkrytie_t1")
    assert sostav("BH09", "S2")[1] == [("BF02", "S2", 1.1, "otkrytie_t1"), ("AZ01", "S2", 1.4, "zakrytie_t")]
    assert sostav("BH12", "S1")[1][1] == ("AY06", "S1", 1.8, "zakrytie_t")
    assert [sostav(h, "S1")[0] for h in VSE] == ["sborka_chlen_ves"] * 3 + ["sborka_promezh"] * 3 + ["sborka_az01"] * 3 + ["sborka_chlen_bolshe"] * 3
    t = tekst_karty()
    assert "Попытки № 1509–1532 (12 вариантов × 2 столбца)" in t and '"bez_luchshih_dnej": 3' in t and "`popytka_nachalo` 1509" in t


@pytest.mark.parametrize("hid", VSE)
def test_sborka_ravna_tablice(hid):
    assert sverit_sborku(hid, zag(hid)) == [], hid


@pytest.mark.parametrize("hid", VSE)
def test_zagruzchik_chitaet_sborku(hid):
    sb = sz.zagruzit(VAR / f"{hid}.json")
    assert isinstance(sb, sz.Sborka) and sb.id == hid and len(sz.hesh(sb)) == 64
    for sid in ("S1", "S2"):
        ozhid = sostav(hid, sid)[1]
        assert [(c.variant.id, c.strategiya, c.ves, c.ispolnenie) for c in getattr(sb, sid)] == ozhid
        for g, *_ in ozhid:
            assert (VAR / f"{g}.json").exists()


def test_heshi_razlichny():
    h = {g: sz.hesh(sz.zagruzit(VAR / f"{g}.json")) for g in VSE}
    assert len(set(h.values())) == 12, sorted(h.items())
    hj = {g: sz.hesh_json(VAR / f"{g}.json") for g in VSE}
    assert len(set(hj.values())) == 12
    for baza in ("BG03", "BG11", "BF02", "AY06", "AZ01"):
        assert sz.hesh_json(VAR / f"{baza}.json") not in hj.values()


def test_spisok_karty_dvenadcat():
    spisok = json.loads((VAR / "KARTOCHKA_56.json").read_text(encoding="utf-8"))
    assert spisok == {"karta": 56, "varianty": VSE, "popytka_nachalo": 1509, "opredelenie": "s_dividendami", "shkala": "kalendarnaya", "bez_luchshih_dnej": 3}
    assert 1509 + 2 * len(VSE) - 1 == 1532


def test_tolkovaniya_nazyvayut_vse():
    t = TOLK.read_text(encoding="utf-8")
    assert "Р511" in t and "Р516" in t
    for hid in VSE:
        assert hid in t
    for sem in ("sborka_chlen_ves", "sborka_promezh", "sborka_az01", "sborka_chlen_bolshe"):
        assert sem in t


def mut(hid, f):
    j = zag(hid)
    f(j)
    return sverit_sborku(hid, j)


@pytest.mark.parametrize("hid,f", [
    ("BH01", lambda j: j["sborka"]["S1"][0].update(variant="BF01")),
    ("BH02", lambda j: j["sborka"]["S2"][0].update(ves=1.1)),
    ("BH03", lambda j: j["sborka"]["S1"][0].update(ispolnenie="zakrytie_t")),
    ("BH04", lambda j: j["sborka"]["S2"].pop()),
    ("BH05", lambda j: j["sborka"]["S1"][1].update(ves=1.4)),
    ("BH06", lambda j: j["sborka"]["S2"][2].update(ispolnenie="otkrytie_t1")),
    ("BH07", lambda j: j["sborka"]["S1"][1].update(variant="AY06")),
    ("BH08", lambda j: j["sborka"]["S2"][1].update(ves=1.4)),
    ("BH09", lambda j: j["sborka"]["S1"][0].update(ves=1.2)),
    ("BH10", lambda j: j["sborka"]["S1"][1].update(strategiya="S2")),
    ("BH11", lambda j: j["sborka"]["S2"][1].update(ves=1.4)),
    ("BH12", lambda j: j.update(semejstvo="sborka_chlen_bolshe_x")),
    ("BH12", lambda j: j.update(ogovorka_lishnee=1)),
])
def test_mutant_sborki_lovitsya(hid, f):
    assert mut(hid, f) != []
