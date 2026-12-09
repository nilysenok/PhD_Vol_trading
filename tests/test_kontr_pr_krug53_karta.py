"""K15-53 + K64, круг 53: члены BE01–BE04 = AR01 с одним изменением (BE01, BE02 — блок `ili` у S2: `polosa` / `polosa_razryva`, окно 20, порог 2,0; BE03, BE04 — `vyhod_vremya` 15:00 / 17:00 у S1 и S2);
сборки BE05–BE13 = таблица `KARTOCHKA_53.md`; загрузчик читает все тринадцать. Ожидание строится из текста карточки, не из JSON. Счёта нет. Мутанты: подмена поля члена, веса, исполнения, состава, стратегии, семейства."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import sborka_zagruzka as sz, variant as vr

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_53.md"
TOLK = DOC / "KRUG_53_opredeleniya.md"
VAR = DOC / "varianty"
CHLENY = ["BE01", "BE02", "BE03", "BE04"]
SBORKI = [f"BE{n:02d}" for n in range(5, 14)]
VSE = CHLENY + SBORKI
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
    return "otkrytie_t1" if variant_id == "AR01" or variant_id in CHLENY else "zakrytie_t"


def pary(cell, sid):
    """«0,2 · J22 + 0,7 · AY06» → [(вариант, стратегия, вес, исполнение)]."""
    return [(g, sid, chislo(w), ispolnenie(g)) for w, g in re.findall(r"([\d,]+) · (\w+)", cell)]


def sostav_yachejki(cell, sid):
    """Состав стратегии sid из ячейки таблицы карточки: «как AZ06» — список варианта; «BEnn, форма А|Б»; «BEnn + 1,4 · AY06»; «0,92 · AR01 + …»."""
    m = re.fullmatch(r"как (\w+)", cell)
    if m:
        return [(c["variant"], c["strategiya"], c["ves"], c["ispolnenie"]) for c in zag(m.group(1))["sborka"][sid]]
    m = re.fullmatch(r"(BE\d\d), форма ([АБ])", cell)
    if m:
        return [(m.group(1), sid, 1.0, "otkrytie_t1")] + (pary("0,2 · J22 + 0,7 · AY06", sid) if m.group(2) == "А" else pary("1,4 · AY06", sid))
    m = re.fullmatch(r"(BE\d\d) \+ ([\d,]+ · \w+)", cell)
    if m:
        return [(m.group(1), sid, 1.0, "otkrytie_t1")] + pary(m.group(2), sid)
    p = pary(cell, sid)
    assert p, cell
    return p


def sostav(hid, sid):
    k = strok_tablicy(hid)
    return k[1].strip("`"), sostav_yachejki(k[2 if sid == "S1" else 3], sid)


def ozhidaemyj_chlen(hid):
    """AR01 + изменение, названное в строке таблицы карточки."""
    izm = strok_tablicy(hid)[1]
    j = copy.deepcopy(zag("AR01"))
    j["id"] = hid
    if "`ili`" in izm:
        sila = re.search(r"`sila` — `(\w+)`", izm).group(1)
        assert "окно 20, порог 2,0" in izm and izm.startswith("S2:")
        j["S2"]["razryv_otkr"]["ili"] = {"sila": sila, "okno": 20, "porog": 2.0}
    else:
        t = re.search(r"vyhod_vremya` — (\d\d:\d\d)", izm).group(1)
        for s in ("S1", "S2"):
            j[s]["razryv_otkr"]["vyhod_vremya"] = t
    return j


def sverit_chlen(hid, j):
    ozhid = ozhidaemyj_chlen(hid)
    bad = [k for k in ("S1", "S2", "dividendy", "den", "semejstvo") if j.get(k) != ozhid[k]]
    if j.get("id") != hid:
        bad.append("id")
    if "KARTOCHKA_53" not in j.get("opisanie", "") or hid not in j.get("opisanie", ""):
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
    if "KARTOCHKA_53" not in j.get("opisanie", "") or hid not in j.get("opisanie", ""):
        bad.append("opisanie")
    if set(j) != SLUZH:
        bad.append("lishnee")
    for sid in ("S1", "S2"):
        ozhid = [{"variant": g, "strategiya": st, "ves": w, "ispolnenie": e} for g, st, w, e in sostav(hid, sid)[1]]
        if j.get("sborka", {}).get(sid) != ozhid:
            bad.append(sid)
    return bad


def test_tablica_karty():
    assert "ili" in strok_tablicy("BE01")[1] and "`polosa`" in strok_tablicy("BE01")[1] and "`polosa_razryva`" in strok_tablicy("BE02")[1]
    assert "15:00" in strok_tablicy("BE03")[1] and "17:00" in strok_tablicy("BE04")[1]
    assert sostav("BE05", "S2")[1] == [("BE01", "S2", 1.0, "otkrytie_t1"), ("AY06", "S2", 1.4, "zakrytie_t")]
    assert sostav("BE07", "S1")[1] == [("BE03", "S1", 1.0, "otkrytie_t1"), ("J22", "S1", 0.2, "zakrytie_t"), ("AY06", "S1", 0.7, "zakrytie_t")]
    assert sostav("BE10", "S2")[1] == [("BE04", "S2", 1.0, "otkrytie_t1"), ("AY06", "S2", 1.4, "zakrytie_t")]
    assert sostav("BE11", "S1")[1] == [("AR01", "S1", 0.92, "otkrytie_t1"), ("J22", "S1", 0.2, "zakrytie_t"), ("AY06", "S1", 1.0, "zakrytie_t")]
    assert sostav("BE12", "S1")[1] == [("AR01", "S1", 0.92, "otkrytie_t1"), ("AY06", "S1", 1.4, "zakrytie_t")]
    assert sostav("BE13", "S1")[1][0] == ("AR01", "S1", 0.96, "otkrytie_t1")
    assert [sostav(h, "S1")[0] for h in SBORKI] == ["sborka_polosa2"] * 2 + ["sborka_vremya"] * 4 + ["sborka_ves_s1"] * 3
    t = tekst_karty()
    assert "Попытки № 1435–1460 (13 вариантов × 2 столбца)" in t and '"bez_luchshih_dnej": 3' in t and "`popytka_nachalo` 1435" in t


@pytest.mark.parametrize("hid", CHLENY)
def test_chlen_raven_obrazcu_plyus_izmenenie(hid):
    assert sverit_chlen(hid, zag(hid)) == []
    o, j = zag("AR01"), zag(hid)
    chuzhoe = [(s, k) for s in ("S1", "S2") for k in j[s]["razryv_otkr"] if j[s]["razryv_otkr"][k] != o[s]["razryv_otkr"].get(k)]
    assert chuzhoe == {"BE01": [("S2", "ili")], "BE02": [("S2", "ili")], "BE03": [("S1", "vyhod_vremya"), ("S2", "vyhod_vremya")], "BE04": [("S1", "vyhod_vremya"), ("S2", "vyhod_vremya")]}[hid]
    assert j["S1"]["ves"] == o["S1"]["ves"] and j["S2"]["ves"] == o["S2"]["ves"]


@pytest.mark.parametrize("hid", CHLENY)
def test_zagruzchik_chitaet_chlen_i_polya(hid):
    v = vr.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.S1.razryv_otkr.porog_storon is not None and v.S2.razryv_otkr.zapas_do_celi == 0.3
    if hid in ("BE01", "BE02"):
        assert v.S2.razryv_otkr.ili.sila == {"BE01": "polosa", "BE02": "polosa_razryva"}[hid] and v.S2.razryv_otkr.ili.okno == 20 and v.S2.razryv_otkr.ili.porog == 2.0
        assert v.S1.razryv_otkr.ili.sila == "polosa_doh"
    else:
        assert v.S1.razryv_otkr.vyhod_vremya == v.S2.razryv_otkr.vyhod_vremya == {"BE03": "15:00", "BE04": "17:00"}[hid]


@pytest.mark.parametrize("hid", SBORKI)
def test_sborka_ravna_tablice(hid):
    assert sverit_sborku(hid, zag(hid)) == [], hid


def test_sborka_polosa2_s1_kak_az06_s2_kak_az04_s_zamenoj():
    for hid, chlen in (("BE05", "BE01"), ("BE06", "BE02")):
        sb = zag(hid)["sborka"]
        assert sb["S1"] == zag("AZ06")["sborka"]["S1"]
        a = copy.deepcopy(zag("AZ04")["sborka"]["S2"])
        a[0]["variant"] = chlen
        assert sb["S2"] == a


def test_sborka_ves_s1_s2_kak_az04_ves_menshe_edinicy():
    for hid, w in (("BE11", 0.92), ("BE12", 0.92), ("BE13", 0.96)):
        sb = zag(hid)["sborka"]
        assert sb["S2"] == zag("AZ04")["sborka"]["S2"] and sb["S1"][0]["ves"] == w < 1.0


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
    assert len(set(h.values())) == 9, sorted(h.items())
    hj = {g: sz.hesh_json(VAR / f"{g}.json") for g in VSE}
    assert len(set(hj.values())) == 13
    for baza in ("AR01", "AY06", "AZ04", "AZ06"):
        assert sz.hesh_json(VAR / f"{baza}.json") not in hj.values()


def test_spisok_karty_trinadcat():
    spisok = json.loads((VAR / "KARTOCHKA_53.json").read_text(encoding="utf-8"))
    assert spisok == {"karta": 53, "varianty": VSE, "popytka_nachalo": 1435, "opredelenie": "s_dividendami", "shkala": "kalendarnaya", "bez_luchshih_dnej": 3}
    assert 1435 + 2 * len(VSE) - 1 == 1460


def test_tolkovaniya_nazyvayut_snyatie_i_vyhod_vremya():
    t = TOLK.read_text(encoding="utf-8")
    assert "K64" in t and "Р497" in t and "15:00" in t and "закрытию" in t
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
    ("BE01", lambda j: j["S2"]["razryv_otkr"]["ili"].update(sila="polosa_razryva")),
    ("BE01", lambda j: j["S2"]["razryv_otkr"]["ili"].update(porog=2.5)),
    ("BE02", lambda j: j["S2"]["razryv_otkr"].pop("ili")),
    ("BE02", lambda j: j["S1"]["razryv_otkr"].update(ili={"sila": "polosa_razryva", "okno": 20, "porog": 2.0})),
    ("BE03", lambda j: j["S1"]["razryv_otkr"].update(vyhod_vremya="17:00")),
    ("BE04", lambda j: j["S2"]["razryv_otkr"].update(vyhod_vremya=None)),
    ("BE03", lambda j: j.update(semejstvo="razryv_otkr")),
])
def test_mutant_chlena_lovitsya(hid, f):
    assert mut_chlen(hid, f) != []


@pytest.mark.parametrize("hid,f", [
    ("BE05", lambda j: j["sborka"]["S2"][0].update(variant="BE02")),
    ("BE05", lambda j: j["sborka"]["S2"][1].update(ves=0.7)),
    ("BE07", lambda j: j["sborka"]["S1"][0].update(ispolnenie="zakrytie_t")),
    ("BE08", lambda j: j["sborka"]["S2"].pop()),
    ("BE09", lambda j: j["sborka"]["S2"][0].update(strategiya="S1")),
    ("BE11", lambda j: j["sborka"]["S1"][0].update(ves=0.96)),
    ("BE13", lambda j: j["sborka"]["S2"][1].update(ves=1.0)),
    ("BE12", lambda j: j.update(semejstvo="sborka_vremya")),
])
def test_mutant_sborki_lovitsya(hid, f):
    assert mut_sborka(hid, f) != []
