"""K15-50, круг 50: члены BB01–BB03 = AY06 с другой базой входа; сборки BB04–BB09 = таблица `KARTOCHKA_50.md`; загрузчик читает все девять.
Ожидание строится из текста карточки, не из JSON. Счёта нет. Мутанты: подмена базы, группы, веса, исполнения, состава, семейства."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import sborka_zagruzka as sz

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_50.md"
TOLK = DOC / "KRUG_50_opredeleniya.md"
VAR = DOC / "varianty"
CHLENY = ["BB01", "BB02", "BB03"]
SBORKI = [f"BB{i:02d}" for i in range(4, 10)]
VSE = CHLENY + SBORKI
SLUZH = {"id", "opisanie", "semejstvo", "ogovorka", "sborka"}
SEMEJSTVA_CHLENOV = {"BB01": "1d_otrasl_div", "BB02": "1d_korzina_div", "BB03": "1d_div"}


def chislo(s):
    return float(s.replace(",", "."))


def tekst_karty():
    return KARTA.read_text(encoding="utf-8")


def strok_tablicy(hid):
    for ln in tekst_karty().split("\n"):
        if re.match(rf"^\| {hid} \|", ln):
            return [c.strip() for c in ln.strip().strip("|").split("|")]
    raise AssertionError(hid)


def sostavy():
    """{id: (семейство, [(вариант, вес, исполнение)])}: AR01 вес 1 `otkrytie_t1`; члены — `zakrytie_t`."""
    assert "AR01 — вес 1, «следующий бар»; дневные члены — «закрытие t»" in tekst_karty()
    r = {}
    for hid in SBORKI:
        k = strok_tablicy(hid)
        chl = [("AR01", 1.0, "otkrytie_t1")]
        for ves, g in re.findall(r"([\d,]+) · (\w+)", k[2]):
            chl.append((g, chislo(ves), "zakrytie_t"))
        r[hid] = (k[1].strip("`"), chl)
    return r


def baza_chlena(hid):
    """Блок входа из таблицы карточки: {'baza': ..., 'gruppy': ...} (gruppy — только если названа)."""
    t = strok_tablicy(hid)[1]
    gr = re.search(r"`gruppy` — `(\w+)`", t)
    ba = re.search(r"`baza` — `(\w+)`", t)
    if gr:
        return {"baza": ba.group(1) if ba else "otnositelno_gruppy", "gruppy": gr.group(1)}
    return {"baza": ba.group(1)}


def zag(hid):
    return json.loads((VAR / f"{hid}.json").read_text(encoding="utf-8"))


def ozhidaemyj_chlen(hid):
    j = copy.deepcopy(zag("AY06"))
    j["id"] = hid
    for s in ("S1", "S2"):
        j[s]["vhod"].pop("gruppy", None)
        j[s]["vhod"].update(baza_chlena(hid))
    return j


def sverit_chlen(hid, j):
    ozhid = ozhidaemyj_chlen(hid)
    bad = [k for k in ("S1", "S2", "dividendy", "den") if j.get(k) != ozhid[k]]
    if j.get("id") != hid:
        bad.append("id")
    if j.get("semejstvo") != SEMEJSTVA_CHLENOV[hid]:
        bad.append("semejstvo")
    if "KARTOCHKA_50" not in j.get("opisanie", "") or hid not in j.get("opisanie", ""):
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
    if "KARTOCHKA_50" not in j.get("opisanie", "") or hid not in j.get("opisanie", ""):
        bad.append("opisanie")
    if set(j) != SLUZH:
        bad.append("lishnee")
    for sid in ("S1", "S2"):
        ozhid = [{"variant": g, "strategiya": sid, "ves": w, "ispolnenie": e} for g, w, e in chl]
        if j.get("sborka", {}).get(sid) != ozhid:
            bad.append(sid)
    return bad


def test_tablica_karty():
    assert baza_chlena("BB01") == {"baza": "otnositelno_gruppy", "gruppy": "otrasli"}
    assert baza_chlena("BB02") == {"baza": "otnositelno_gruppy", "gruppy": "vse"}
    assert baza_chlena("BB03") == {"baza": "cena"}
    r = sostavy()
    assert sorted(r) == SBORKI
    assert r["BB04"] == ("sborka_otrasl", [("AR01", 1.0, "otkrytie_t1"), ("J22", 0.2, "zakrytie_t"), ("AY06", 0.7, "zakrytie_t"), ("BB01", 0.5, "zakrytie_t")])
    assert r["BB05"][1] == [("AR01", 1.0, "otkrytie_t1"), ("AY06", 1.4, "zakrytie_t"), ("BB01", 0.5, "zakrytie_t")]
    assert r["BB07"][0] == "sborka_korzina" and r["BB07"][1][2] == ("BB02", 0.5, "zakrytie_t")
    assert r["BB08"][1][3] == ("BB03", 0.5, "zakrytie_t") and r["BB09"][0] == "sborka_cena"
    t = tekst_karty()
    assert "Попытки № 1373–1390 (9 вариантов × 2 столбца)" in t and '"bez_luchshih_dnej": 3' in t and "`popytka_nachalo` 1373" in t


@pytest.mark.parametrize("hid", CHLENY)
def test_chlen_raven_ay06_plyus_baza(hid):
    assert sverit_chlen(hid, zag(hid)) == []
    ay, j = zag("AY06"), zag(hid)
    for s in ("S1", "S2"):
        a, b = copy.deepcopy(j[s]), copy.deepcopy(ay[s])
        assert a != b and a["vhod"]["baza"] != b["vhod"]["baza"], (hid, s)
        for d in (a, b):
            d["vhod"].pop("baza")
            d["vhod"].pop("gruppy", None)
        assert a == b, (hid, s)
        assert a["vhod"]["okno"] == 50 and a["vhod"]["porog"] == 2.5 and a["dop"] == {"rezhim_vol_max": 1.0}
        assert ("gruppy" in j[s]["vhod"]) == (hid != "BB03")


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


@pytest.mark.parametrize("hid", CHLENY)
def test_zagruzchik_chitaet_chlen(hid):
    from moex_volatility.kontr.pravila import variant as vr
    v = vr.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid
    ozhid = baza_chlena(hid)
    for s in (v.S1, v.S2):
        assert s.vhod.baza == ozhid["baza"] and s.vhod.gruppy == ozhid.get("gruppy", "")
        assert s.rynok is not None and s.dop.rezhim_vol_max == 1.0


def test_heshi_razlichny():
    h = {g: sz.hesh(sz.zagruzit(VAR / f"{g}.json")) for g in SBORKI}
    assert len(set(h.values())) == 6, sorted(h.items())
    hj = {g: sz.hesh_json(VAR / f"{g}.json") for g in VSE}
    assert len(set(hj.values())) == 9
    for baza in ("AY06", "AZ04", "AZ06"):
        assert sz.hesh_json(VAR / f"{baza}.json") not in hj.values()


def test_spisok_karty_devyat():
    spisok = json.loads((VAR / "KARTOCHKA_50.json").read_text(encoding="utf-8"))
    assert spisok == {"karta": 50, "varianty": VSE, "popytka_nachalo": 1373,
                      "opredelenie": "s_dividendami", "shkala": "kalendarnaya", "bez_luchshih_dnej": 3}
    for hid in spisok["varianty"]:
        assert sz.hesh_json(VAR / f"{hid}.json")


def test_tolkovaniya_zapisany():
    t = TOLK.read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(479, 479 + len(nomera))) and len(nomera) >= 6
    for tema in ("`otnositelno_gruppy`", "`otrasli`", "`vse`", "`cena`", "`1d_otrasl_div`", "`1d_korzina_div`", "`1d_div`", "`sborka_otrasl`",
                 "`sborka_korzina`", "`sborka_cena`", "BB01.json` … `BB09.json", "`KARTOCHKA_50.json`", "Р1–Р478", "1373", "K61b", "AZ04", "AZ06",
                 "`zakrytie_t`", "`otkrytie_t1`", "≥ 2022 не читались", "kand.py", "9050"):
        assert tema in t, tema


def test_myutanty_pojmany():
    rows = sostavy()
    cases_chlen = [
        ("BB01", lambda m: m["S1"]["vhod"].__setitem__("gruppy", "vse"), ["S1"]),
        ("BB01", lambda m: m["S2"]["vhod"].__setitem__("baza", "otnositelno_indeksa"), ["S2"]),
        ("BB02", lambda m: m["S1"]["vhod"].__setitem__("gruppy", "otrasli"), ["S1"]),
        ("BB03", lambda m: m["S2"]["vhod"].__setitem__("gruppy", "vse"), ["S2"]),
        ("BB03", lambda m: m["S1"]["vhod"].__setitem__("porog", 2.0), ["S1"]),
        ("BB01", lambda m: m["S2"].pop("rynok"), ["S2"]),
        ("BB02", lambda m: m["S1"].pop("dop"), ["S1"]),
        ("BB03", lambda m: m.__setitem__("semejstvo", "1d_korzina_div"), ["semejstvo"]),
    ]
    for hid, mut, want in cases_chlen:
        m = copy.deepcopy(zag(hid))
        assert sverit_chlen(hid, m) == []
        mut(m)
        assert sverit_chlen(hid, m) == want, (hid, want)
    sb = lambda sid, n, k, v: (lambda x: x["sborka"][sid][n].__setitem__(k, v))
    top = lambda k, v: (lambda x: x.__setitem__(k, v))
    cases = [
        ("BB04", sb("S1", 3, "ves", 0.7), ["S1"]), ("BB06", sb("S2", 3, "ves", 0.2), ["S2"]),
        ("BB05", sb("S1", 1, "ves", 0.7), ["S1"]), ("BB07", sb("S1", 2, "ves", 1.0), ["S1"]),
        ("BB09", sb("S1", 2, "variant", "BB02"), ["S1"]), ("BB08", sb("S2", 3, "variant", "BB01"), ["S2"]),
        ("BB06", sb("S2", 3, "ispolnenie", "otkrytie_t1"), ["S2"]), ("BB04", sb("S1", 0, "ispolnenie", "zakrytie_t"), ["S1"]),
        ("BB07", lambda x: x["sborka"]["S2"].pop(2), ["S2"]), ("BB04", sb("S1", 3, "strategiya", "S2"), ["S1"]),
        ("BB04", top("semejstvo", "sborka_cena"), ["semejstvo"]), ("BB09", top("semejstvo", "sborka_otrasl"), ["semejstvo"]),
        ("BB05", top("id", "BB04"), ["id"]), ("BB06", top("dividendy", True), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit_sborku(hid, m, rows) == []
        mut(m)
        assert sverit_sborku(hid, m, rows) == want, (hid, want)
