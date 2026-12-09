"""K15-55, круг 55: двенадцать сборок BG01–BG12 = таблица `KARTOCHKA_55.md`; загрузчик читает все двенадцать.
Ожидание строится из текста карточки, не из JSON. Счёта нет. Мутанты: подмена веса, исполнения, состава, стратегии, семейства."""
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import sborka_zagruzka as sz

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_55.md"
TOLK = DOC / "KRUG_55_opredeleniya.md"
VAR = DOC / "varianty"
VSE = [f"BG{n:02d}" for n in range(1, 13)]
RAZRYV = {"BE03", "BF01", "BF02"}
SLUZH = {"id", "opisanie", "semejstvo", "ogovorka", "sborka"}
FORMA = {"А": "0,2 · J22 + 0,7 · AY06", "Б": "1,4 · AY06"}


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
    cell = k[2]
    for b, tail in FORMA.items():
        if cell.endswith(f" + {b}"):
            cell = cell[: -len(b)] + tail
    out = []
    for chast in cell.split(" + "):
        w, g = re.fullmatch(r"([\d,]+) · (\w+)", chast.strip()).groups()
        out.append((g, sid, chislo(w), "otkrytie_t1" if g in RAZRYV else "zakrytie_t"))
    return k[1].strip("`"), out


def sverit_sborku(hid, j):
    bad = []
    if j.get("id") != hid:
        bad.append("id")
    if j.get("semejstvo") != sostav(hid, "S1")[0]:
        bad.append("semejstvo")
    if "KARTOCHKA_55" not in j.get("opisanie", "") or hid not in j.get("opisanie", ""):
        bad.append("opisanie")
    if set(j) != SLUZH:
        bad.append("lishnee")
    for sid in ("S1", "S2"):
        ozhid = [{"variant": g, "strategiya": st, "ves": w, "ispolnenie": e} for g, st, w, e in sostav(hid, sid)[1]]
        if j.get("sborka", {}).get(sid) != ozhid:
            bad.append(sid)
    return bad


def test_tablica_karty():
    assert sostav("BG01", "S1")[1] == [("BF02", "S1", 1.1, "otkrytie_t1"), ("J22", "S1", 0.2, "zakrytie_t"), ("AY06", "S1", 0.7, "zakrytie_t")]
    assert sostav("BG06", "S2")[1][0] == ("BF01", "S2", 1.2, "otkrytie_t1")
    assert [g for g, *_ in sostav("BG07", "S1")[1]] == ["BF01", "BE03", "J22", "AY06"]
    assert [w for _, _, w, _ in sostav("BG08", "S1")[1][:3]] == [0.383, 0.384, 0.383]
    assert sostav("BG10", "S2")[1] == [("BF02", "S2", 1.05, "otkrytie_t1"), ("AY06", "S2", 1.4, "zakrytie_t")]
    assert [sostav(h, "S1")[0] for h in VSE] == ["sborka_ves14"] * 3 + ["sborka_ves13"] * 3 + ["sborka_ans_vremya"] * 3 + ["sborka_ran_chlen"] * 3
    t = tekst_karty()
    assert "Попытки № 1485–1508 (12 вариантов × 2 столбца)" in t and '"bez_luchshih_dnej": 3' in t and "`popytka_nachalo` 1485" in t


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
    for baza in ("BF05", "BF08", "BF01", "BF02", "BE03", "AY06"):
        assert sz.hesh_json(VAR / f"{baza}.json") not in hj.values()


def test_spisok_karty_dvenadcat():
    spisok = json.loads((VAR / "KARTOCHKA_55.json").read_text(encoding="utf-8"))
    assert spisok == {"karta": 55, "varianty": VSE, "popytka_nachalo": 1485, "opredelenie": "s_dividendami", "shkala": "kalendarnaya", "bez_luchshih_dnej": 3}
    assert 1485 + 2 * len(VSE) - 1 == 1508


def test_tolkovaniya_nazyvayut_vse():
    t = TOLK.read_text(encoding="utf-8")
    assert "Р506" in t and "Р510" in t
    for hid in VSE:
        assert hid in t
    for sem in ("sborka_ves14", "sborka_ves13", "sborka_ans_vremya", "sborka_ran_chlen"):
        assert sem in t


def mut(hid, f):
    j = zag(hid)
    f(j)
    return sverit_sborku(hid, j)


@pytest.mark.parametrize("hid,f", [
    ("BG01", lambda j: j["sborka"]["S1"][0].update(variant="BF01")),
    ("BG02", lambda j: j["sborka"]["S2"][0].update(ves=1.1)),
    ("BG03", lambda j: j["sborka"]["S1"][0].update(ispolnenie="zakrytie_t")),
    ("BG04", lambda j: j["sborka"]["S2"].pop()),
    ("BG05", lambda j: j["sborka"]["S1"][1].update(ves=0.7)),
    ("BG06", lambda j: j["sborka"]["S2"][2].update(ispolnenie="otkrytie_t1")),
    ("BG07", lambda j: j["sborka"]["S1"][1].update(variant="BF02")),
    ("BG08", lambda j: j["sborka"]["S2"][1].update(ves=0.383)),
    ("BG09", lambda j: j["sborka"]["S1"][0].update(ves=0.575)),
    ("BG10", lambda j: j["sborka"]["S1"][1].update(strategiya="S2")),
    ("BG11", lambda j: j["sborka"]["S2"][1].update(ves=1.8)),
    ("BG12", lambda j: j.update(semejstvo="sborka_ran_chlen_x")),
    ("BG12", lambda j: j.update(ogovorka_lishnee=1)),
])
def test_mutant_sborki_lovitsya(hid, f):
    assert mut(hid, f) != []
