"""K15-49, круг 49: члены BA01–BA03 = AY06 с одним изменением; сборки BA04–BA09 = таблица `KARTOCHKA_49.md`; загрузчик читает все девять.
Ожидание строится из текста карточки, не из JSON. Счёта нет. Мутанты: подмена поля члена, веса, исполнения, состава, семейства."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import sborka_zagruzka as sz

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_49.md"
TOLK = DOC / "KRUG_49_opredeleniya.md"
VAR = DOC / "varianty"
CHLENY = ["BA01", "BA02", "BA03"]
SBORKI = [f"BA{i:02d}" for i in range(4, 10)]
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


def sostavy():
    """{id: (семейство, [(вариант, вес, исполнение)])} — AR01 вес 1 `otkrytie_t1` (по тексту карточки); члены — `zakrytie_t`."""
    assert "AR01 — вес 1, «следующий бар»; члены индекса — «закрытие t»" in tekst_karty()
    r = {}
    for hid in SBORKI:
        k = strok_tablicy(hid)
        chl = [("AR01", 1.0, "otkrytie_t1")]
        for ves, g in re.findall(r"([\d,]+) · (\w+)", k[2]):
            chl.append((g, chislo(ves), "zakrytie_t"))
        r[hid] = (k[1].strip("`"), chl)
    return r


def izmenenie(hid):
    """Изменение члена из таблицы карточки: (путь, значение) или (путь, None) = ключ убран."""
    t = strok_tablicy(hid)[1]
    if t == "без `dop.rezhim_vol_max`":
        return ("dop", None)
    m = re.fullmatch(r"`([\w.]+)` (\d+)", t)
    assert m, t
    return (m.group(1), int(m.group(2)))


def zag(hid):
    return json.loads((VAR / f"{hid}.json").read_text(encoding="utf-8"))


def primenit(d, put, znach):
    kl = put.split(".")
    for k in kl[:-1]:
        d = d[k]
    if znach is None:
        d.pop(kl[-1])
    else:
        d[kl[-1]] = znach


def ozhidaemyj_chlen(hid):
    j = copy.deepcopy(zag("AY06"))
    j["id"] = hid
    put, znach = izmenenie(hid)
    for s in ("S1", "S2"):
        primenit(j[s], put, znach)
    return j


def sverit_chlen(hid, j):
    ozhid = ozhidaemyj_chlen(hid)
    bad = [k for k in ("S1", "S2", "dividendy", "den") if j.get(k) != ozhid[k]]
    if j.get("id") != hid:
        bad.append("id")
    if j.get("semejstvo") != "indeks":
        bad.append("semejstvo")
    if "KARTOCHKA_49" not in j.get("opisanie", "") or hid not in j.get("opisanie", ""):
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
    if "KARTOCHKA_49" not in j.get("opisanie", "") or hid not in j.get("opisanie", ""):
        bad.append("opisanie")
    if set(j) != SLUZH:
        bad.append("lishnee")
    for sid in ("S1", "S2"):
        ozhid = [{"variant": g, "strategiya": sid, "ves": w, "ispolnenie": e} for g, w, e in chl]
        if j.get("sborka", {}).get(sid) != ozhid:
            bad.append(sid)
    return bad


def test_tablica_karty():
    assert [izmenenie(h) for h in CHLENY] == [("vyhod.max_bar", 8), ("dop", None), ("rynok.okno", 100)]
    r = sostavy()
    assert sorted(r) == SBORKI
    assert r["BA04"] == ("sborka_silnyj_srok", [("AR01", 1.0, "otkrytie_t1"), ("BA01", 1.4, "zakrytie_t")])
    assert r["BA07"] == ("sborka_silnyj_bez_rezhima", [("AR01", 1.0, "otkrytie_t1"), ("J22", 0.2, "zakrytie_t"), ("BA02", 0.7, "zakrytie_t")])
    assert r["BA08"][1][1] == ("BA03", 1.4, "zakrytie_t") and r["BA09"][0] == "sborka_silnyj_rynok"
    t = tekst_karty()
    assert "Попытки № 1355–1372 (9 вариантов × 2 столбца)" in t and '"bez_luchshih_dnej": 3' in t and "`popytka_nachalo` 1355" in t


@pytest.mark.parametrize("hid", CHLENY)
def test_chlen_raven_ay06_plyus_izmenenie(hid):
    assert sverit_chlen(hid, zag(hid)) == []
    ay, j = zag("AY06"), zag(hid)
    put, _ = izmenenie(hid)
    for s in ("S1", "S2"):
        a, b = copy.deepcopy(j[s]), copy.deepcopy(ay[s])
        assert a != b, (hid, s)
        for d in (a, b):
            kl = put.split(".")
            d[kl[0]].pop(kl[1]) if len(kl) == 2 else d.pop(kl[0], None)
        assert a == b, (hid, s)


def test_ba02_bez_bloka_dop():
    for s in ("S1", "S2"):
        assert "dop" not in zag("BA02")[s] and "dop" in zag("AY06")[s]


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
    h = {g: sz.hesh(sz.zagruzit(VAR / f"{g}.json")) for g in SBORKI}
    assert len(set(h.values())) == 6, sorted(h.items())
    hj = {g: sz.hesh_json(VAR / f"{g}.json") for g in VSE}
    assert len(set(hj.values())) == 9
    for baza in ("AY06", "AZ04", "AZ06"):
        assert sz.hesh_json(VAR / f"{baza}.json") not in hj.values()


def test_spisok_karty_devyat():
    spisok = json.loads((VAR / "KARTOCHKA_49.json").read_text(encoding="utf-8"))
    assert spisok == {"karta": 49, "varianty": VSE, "popytka_nachalo": 1355,
                      "opredelenie": "s_dividendami", "shkala": "kalendarnaya", "bez_luchshih_dnej": 3}
    for hid in spisok["varianty"]:
        assert sz.hesh_json(VAR / f"{hid}.json")


def test_tolkovaniya_zapisany():
    t = TOLK.read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(473, 473 + len(nomera))) and len(nomera) >= 6
    for tema in ("`vyhod.max_bar`", "`rynok.okno`", "`dop.rezhim_vol_max`", "`null`", "`sborka_silnyj_srok`", "`sborka_silnyj_bez_rezhima`",
                 "`sborka_silnyj_rynok`", "BA01.json` … `BA09.json", "`KARTOCHKA_49.json`", "Р1–Р472", "1355", "K61b", "AZ04", "AZ06",
                 "`zakrytie_t`", "`otkrytie_t1`", "≥ 2022 не читались", "kand.py"):
        assert tema in t, tema


def test_myutanty_pojmany():
    rows = sostavy()
    m = copy.deepcopy(zag("BA01"))
    m["S1"]["vyhod"]["max_bar"] = 5
    assert sverit_chlen("BA01", m) == ["S1"]
    m = copy.deepcopy(zag("BA01"))
    m["S2"]["vyhod"]["max_bar"] = 9
    assert sverit_chlen("BA01", m) == ["S2"]
    m = copy.deepcopy(zag("BA02"))
    m["S1"]["dop"] = {"rezhim_vol_max": 1.0}
    assert sverit_chlen("BA02", m) == ["S1"]
    m = copy.deepcopy(zag("BA03"))
    m["S2"]["rynok"]["okno"] = 200
    assert sverit_chlen("BA03", m) == ["S2"]
    m = copy.deepcopy(zag("BA03"))
    m["S1"]["vhod"]["porog"] = 2.0
    assert sverit_chlen("BA03", m) == ["S1"]
    sb = lambda sid, n, k, v: (lambda x: x["sborka"][sid][n].__setitem__(k, v))
    top = lambda k, v: (lambda x: x.__setitem__(k, v))
    cases = [
        ("BA04", sb("S1", 1, "ves", 1.0), ["S1"]), ("BA06", sb("S2", 1, "ves", 0.7), ["S2"]),
        ("BA04", sb("S1", 0, "ves", 1.06), ["S1"]), ("BA05", sb("S1", 1, "ves", 0.7), ["S1"]),
        ("BA09", sb("S1", 2, "variant", "BA02"), ["S1"]), ("BA08", sb("S2", 1, "variant", "AY06"), ["S2"]),
        ("BA06", sb("S2", 1, "ispolnenie", "otkrytie_t1"), ["S2"]), ("BA04", sb("S1", 0, "ispolnenie", "zakrytie_t"), ["S1"]),
        ("BA07", lambda x: x["sborka"]["S2"].pop(1), ["S2"]), ("BA04", sb("S1", 1, "strategiya", "S2"), ["S1"]),
        ("BA04", top("semejstvo", "sborka_silnyj_rynok"), ["semejstvo"]), ("BA09", top("semejstvo", "sborka_silnyj_srok"), ["semejstvo"]),
        ("BA05", top("id", "BA04"), ["id"]), ("BA06", top("dividendy", True), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit_sborku(hid, m, rows) == []
        mut(m)
        assert sverit_sborku(hid, m, rows) == want, (hid, want)
