"""K15-57, круг 57: члены BI01, BI02 = BF02 с единственным изменением — блоком `ves.posle` (у S1 и S2);
сборки BI03–BI10 = таблица `KARTOCHKA_57.md`; загрузчик читает все десять. Ожидание строится из текста карточки, не из JSON. Счёта нет.
Мутанты: подмена `posle`, веса, исполнения, состава, стратегии, семейства."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import sborka_zagruzka as sz, variant as vr

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_57.md"
TOLK = DOC / "KRUG_57_opredeleniya.md"
VAR = DOC / "varianty"
CHLENY = ["BI01", "BI02"]
SBORKI = [f"BI{n:02d}" for n in range(3, 11)]
VSE = CHLENY + SBORKI
RAZRYV = {"BF02", "BE03", "BI01", "BI02"}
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
    k = strok_tablicy(hid)
    cell = re.sub(r" — \*\*.*\*\*$", "", k[2])
    out = []
    for w, g in re.findall(r"([\d,]+) · (\w+)", cell):
        out.append((g, sid, chislo(w), "otkrytie_t1" if g in RAZRYV else "zakrytie_t"))
    return k[1].strip("`"), out


def ozhidaemyj_chlen(hid):
    """BF02 + блок `ves.posle`, названный в строке таблицы карточки."""
    cell = strok_tablicy(hid)[1]
    j = copy.deepcopy(zag("BF02"))
    j["id"] = hid
    m = re.search(r"после (\d+) убыточного дня ×([\d,]+)", cell)
    for s in ("S1", "S2"):
        if m:
            j[s]["ves"]["posle"] = {"ishod": "ubytok", "dnej": int(m.group(1)), "koef": chislo(m.group(2))}
        else:
            assert "`ves.posle` нет" in cell
            j[s]["ves"].pop("posle")
    return j


def sverit_chlen(hid, j):
    ozhid = ozhidaemyj_chlen(hid)
    bad = [k for k in ("S1", "S2", "dividendy", "den") if j.get(k) != ozhid[k]]
    if j.get("id") != hid:
        bad.append("id")
    if j.get("semejstvo") != "razryv_otkr":
        bad.append("semejstvo")
    if "KARTOCHKA_57" not in j.get("opisanie", "") or hid not in j.get("opisanie", ""):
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
    if "KARTOCHKA_57" not in j.get("opisanie", "") or hid not in j.get("opisanie", ""):
        bad.append("opisanie")
    if set(j) != SLUZH:
        bad.append("lishnee")
    for sid in ("S1", "S2"):
        ozhid = [{"variant": g, "strategiya": st, "ves": w, "ispolnenie": e} for g, st, w, e in sostav(hid, sid)[1]]
        if j.get("sborka", {}).get(sid) != ozhid:
            bad.append(sid)
    return bad


def test_tablica_karty():
    assert "после 1 убыточного дня ×0,5" in strok_tablicy("BI01")[1] and "`ves.posle` нет" in strok_tablicy("BI02")[1]
    assert sostav("BI03", "S1")[1] == [("BF02", "S1", 1.23, "otkrytie_t1"), ("AY06", "S1", 1.4, "zakrytie_t")]
    assert [sostav(h, "S2")[1][0][2] for h in ("BI04", "BI05")] == [1.22, 1.24]
    assert sostav("BI06", "S2")[1] == [("BF02", "S2", 0.62, "otkrytie_t1"), ("BE03", "S2", 0.62, "otkrytie_t1"), ("AY06", "S2", 1.4, "zakrytie_t")]
    assert sostav("BI07", "S1")[1][:2] == [("BF02", "S1", 0.82, "otkrytie_t1"), ("BE03", "S1", 0.41, "otkrytie_t1")]
    assert sostav("BI08", "S1")[1] == [("BI01", "S1", 1.23, "otkrytie_t1"), ("AY06", "S1", 1.4, "zakrytie_t")]
    assert sostav("BI09", "S2")[1][0] == ("BI01", "S2", 1.3, "otkrytie_t1")
    assert sostav("BI10", "S1")[1][0] == ("BI02", "S1", 1.15, "otkrytie_t1")
    assert [sostav(h, "S1")[0] for h in SBORKI] == ["sborka_tochka"] * 3 + ["sborka_ans_1415"] * 2 + ["sborka_posle"] * 3
    t = tekst_karty()
    assert "Попытки № 1533–1552 (10 вариантов × 2 столбца)" in t and '"bez_luchshih_dnej": 3' in t and "`popytka_nachalo` 1533" in t


@pytest.mark.parametrize("hid", CHLENY)
def test_chlen_raven_bf02_plyus_posle(hid):
    assert sverit_chlen(hid, zag(hid)) == []
    o, j = zag("BF02"), zag(hid)
    chuzhoe = [(s, k) for s in ("S1", "S2") for k in j[s] if j[s][k] != o[s][k]]
    assert chuzhoe == [("S1", "ves"), ("S2", "ves")]
    for s in ("S1", "S2"):
        assert j[s]["ves"]["mnozhitel"] == o[s]["ves"]["mnozhitel"]
        assert j[s]["razryv_otkr"] == o[s]["razryv_otkr"]
    ozh = {"BI01": {"ishod": "ubytok", "dnej": 1, "koef": 0.5}, "BI02": None}[hid]
    assert [zag(hid)[s]["ves"].get("posle") for s in ("S1", "S2")] == [ozh, ozh]
    assert o["S1"]["ves"]["posle"]["dnej"] == 2


@pytest.mark.parametrize("hid", CHLENY)
def test_zagruzchik_chitaet_chlen(hid):
    v = vr.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid
    for s in (v.S1, v.S2):
        assert s.razryv_otkr.vyhod_vremya == "14:00"
        assert s.ves.mnozhitel == {"S1": 2.6, "S2": 2.2}[("S1" if s is v.S1 else "S2")]
    assert (v.S1.ves.posle is None) == (hid == "BI02")
    assert (v.S2.ves.posle is None) == (hid == "BI02")


@pytest.mark.parametrize("hid", SBORKI)
def test_sborka_ravna_tablice(hid):
    assert sverit_sborku(hid, zag(hid)) == [], hid


@pytest.mark.parametrize("hid", SBORKI)
def test_zagruzchik_chitaet_sborku(hid):
    sb = sz.zagruzit(VAR / f"{hid}.json")
    assert isinstance(sb, sz.Sborka) and sb.id == hid and len(sz.hesh(sb)) == 64
    for sid in ("S1", "S2"):
        ozhid = sostav(hid, sid)[1]
        assert [(c.variant.id, c.strategiya, c.ves, c.ispolnenie) for c in getattr(sb, sid)] == ozhid
        for g, *_ in ozhid:
            assert (VAR / f"{g}.json").exists()


def test_heshi_razlichny():
    h = {g: sz.hesh(sz.zagruzit(VAR / f"{g}.json")) for g in SBORKI}
    assert len(set(h.values())) == 8, sorted(h.items())
    hj = {g: sz.hesh_json(VAR / f"{g}.json") for g in VSE}
    assert len(set(hj.values())) == 10
    hv = {g: vr.hesh(vr.zagruzit(VAR / f"{g}.json")) for g in CHLENY + ["BF02"]}
    assert len(set(hv.values())) == 3, hv
    for baza in ("BF02", "BE03", "AY06", "BH03"):
        assert sz.hesh_json(VAR / f"{baza}.json") not in hj.values()


def test_spisok_karty_desyat():
    spisok = json.loads((VAR / "KARTOCHKA_57.json").read_text(encoding="utf-8"))
    assert spisok == {"karta": 57, "varianty": VSE, "popytka_nachalo": 1533, "opredelenie": "s_dividendami", "shkala": "kalendarnaya", "bez_luchshih_dnej": 3}
    assert 1533 + 2 * len(VSE) - 1 == 1552


def test_tolkovaniya_nazyvayut_vse():
    t = TOLK.read_text(encoding="utf-8")
    assert "Р517" in t and "Р521" in t
    for hid in VSE:
        assert hid in t
    for sem in ("sborka_tochka", "sborka_ans_1415", "sborka_posle"):
        assert sem in t


# --- мутанты: сверка обязана заметить подмену ---
def mut(sverka, hid, f):
    j = zag(hid)
    f(j)
    return sverka(hid, j)


@pytest.mark.parametrize("hid,f", [
    ("BI01", lambda j: j["S1"]["ves"]["posle"].update(dnej=2)),
    ("BI01", lambda j: j["S2"]["ves"]["posle"].update(koef=0.6)),
    ("BI01", lambda j: j["S2"]["ves"]["posle"].update(ishod="pribyl")),
    ("BI01", lambda j: j["S1"]["ves"].update(mnozhitel=2.5)),
    ("BI02", lambda j: j["S1"]["ves"].update(posle={"ishod": "ubytok", "dnej": 2, "koef": 0.5})),
    ("BI02", lambda j: j["S2"]["ves"].update(posle=None)),
    ("BI02", lambda j: j["S2"]["razryv_otkr"].update(vyhod_vremya="15:00")),
    ("BI01", lambda j: j.update(semejstvo="sborka")),
])
def test_mutant_chlena_lovitsya(hid, f):
    assert mut(sverit_chlen, hid, f) != []


@pytest.mark.parametrize("hid,f", [
    ("BI03", lambda j: j["sborka"]["S1"][0].update(variant="BF01")),
    ("BI04", lambda j: j["sborka"]["S2"][0].update(ves=1.23)),
    ("BI05", lambda j: j["sborka"]["S1"][0].update(ispolnenie="zakrytie_t")),
    ("BI06", lambda j: j["sborka"]["S2"].pop(1)),
    ("BI07", lambda j: j["sborka"]["S1"][1].update(ves=0.82)),
    ("BI08", lambda j: j["sborka"]["S1"][0].update(variant="BI02")),
    ("BI09", lambda j: j["sborka"]["S2"][1].update(ves=1.0)),
    ("BI10", lambda j: j["sborka"]["S1"][1].update(strategiya="S2")),
    ("BI10", lambda j: j.update(semejstvo="sborka_posle_x")),
    ("BI03", lambda j: j.update(ogovorka_lishnee=1)),
])
def test_mutant_sborki_lovitsya(hid, f):
    assert mut(sverit_sborku, hid, f) != []
