"""K15-51, круг 51: члены BC01–BC04 = образец (AR01 или AY06) с одним полем карточки; сборки BC05–BC10 = таблица `KARTOCHKA_51.md`; загрузчик читает все десять.
Ожидание строится из текста карточки, не из JSON. Счёта нет. Мутанты: подмена окна, режима, веса, исполнения, состава, семейства."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import sborka_zagruzka as sz

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_51.md"
TOLK = DOC / "KRUG_51_opredeleniya.md"
VAR = DOC / "varianty"
CHLENY = ["BC01", "BC02", "BC03", "BC04"]
SBORKI = [f"BC{i:02d}" for i in range(5, 11)]
VSE = CHLENY + SBORKI
SLUZH = {"id", "opisanie", "semejstvo", "ogovorka", "sborka"}
RAZRYV = {"AR01", "BC01", "BC02"}
TRETX = 1 / 3


def chislo(s):
    return float(s.replace(",", "."))


def tekst_karty():
    return KARTA.read_text(encoding="utf-8")


def strok_tablicy(hid):
    for ln in tekst_karty().split("\n"):
        if re.match(rf"^\| {hid} \|", ln):
            return [c.strip() for c in ln.strip().strip("|").split("|")]
    raise AssertionError(hid)


def izmenenie_chlena(hid):
    """(образец, путь поля, новое значение) из таблицы карточки."""
    t = strok_tablicy(hid)[1]
    obr = re.match(r"(\w+) с ", t).group(1)
    m = re.search(r"`(razryv_otkr\.okno|vhod\.okno)` (\d+)", t)
    if m:
        return obr, m.group(1), int(m.group(2))
    m = re.search(r"`trend\.rezhim` — `(\w+)`", t)
    return obr, "trend.rezhim", m.group(1)


def sostavy():
    """{id: (семейство, [(вариант, вес, исполнение)])}; R3 раскрывается в три члена разрыва по 1/3."""
    t = tekst_karty()
    assert "R3 = AR01 / 3 + BC01 / 3 + BC02 / 3" in t
    assert "члены разрыва — «следующий бар»; дневные — «закрытие t»" in t
    r = {}
    for hid in SBORKI:
        k = strok_tablicy(hid)
        chl = []
        for tok in [x.strip() for x in k[2].split(" + ")]:
            if tok == "R3":
                chl += [(g, TRETX, "otkrytie_t1") for g in ("AR01", "BC01", "BC02")]
            elif tok == "AR01":
                chl.append(("AR01", 1.0, "otkrytie_t1"))
            else:
                ves, g = re.match(r"([\d,]+) · (\w+)$", tok).groups()
                chl.append((g, chislo(ves), "otkrytie_t1" if g in RAZRYV else "zakrytie_t"))
        r[hid] = (k[1].strip("`"), chl)
    return r


def zag(hid):
    return json.loads((VAR / f"{hid}.json").read_text(encoding="utf-8"))


def ozhidaemyj_chlen(hid):
    obr, pole, znach = izmenenie_chlena(hid)
    j = copy.deepcopy(zag(obr))
    j["id"] = hid
    for s in ("S1", "S2"):
        blok, kl = pole.split(".")
        j[s][blok][kl] = znach if kl != "rezhim" else znach
        if pole == "trend.rezhim":
            j[s]["trend"] = {"rezhim": znach}
    return j


def sverit_chlen(hid, j):
    ozhid = ozhidaemyj_chlen(hid)
    bad = [k for k in ("S1", "S2", "dividendy", "den", "semejstvo") if j.get(k) != ozhid[k]]
    if j.get("id") != hid:
        bad.append("id")
    if "KARTOCHKA_51" not in j.get("opisanie", "") or hid not in j.get("opisanie", ""):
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
    if "KARTOCHKA_51" not in j.get("opisanie", "") or hid not in j.get("opisanie", ""):
        bad.append("opisanie")
    if set(j) != SLUZH:
        bad.append("lishnee")
    for sid in ("S1", "S2"):
        ozhid = [{"variant": g, "strategiya": sid, "ves": w, "ispolnenie": e} for g, w, e in chl]
        if j.get("sborka", {}).get(sid) != ozhid:
            bad.append(sid)
    return bad


def test_tablica_karty():
    assert izmenenie_chlena("BC01") == ("AR01", "razryv_otkr.okno", 15)
    assert izmenenie_chlena("BC02") == ("AR01", "razryv_otkr.okno", 30)
    assert izmenenie_chlena("BC03") == ("AY06", "vhod.okno", 100)
    assert izmenenie_chlena("BC04") == ("AY06", "trend.rezhim", "net")
    r = sostavy()
    assert sorted(r) == SBORKI
    assert r["BC05"] == ("sborka_ansambl", [("AR01", TRETX, "otkrytie_t1"), ("BC01", TRETX, "otkrytie_t1"), ("BC02", TRETX, "otkrytie_t1"),
                                            ("J22", 0.2, "zakrytie_t"), ("AY06", 0.7, "zakrytie_t")])
    assert r["BC06"][1][3] == ("AY06", 1.4, "zakrytie_t") and len(r["BC06"][1]) == 4
    assert r["BC07"] == ("sborka_okno100", [("AR01", 1.0, "otkrytie_t1"), ("J22", 0.2, "zakrytie_t"), ("AY06", 0.35, "zakrytie_t"), ("BC03", 0.35, "zakrytie_t")])
    assert r["BC08"][1] == [("AR01", 1.0, "otkrytie_t1"), ("AY06", 0.7, "zakrytie_t"), ("BC03", 0.7, "zakrytie_t")]
    assert r["BC09"][0] == "sborka_bez_trenda" and r["BC10"][1][1] == ("BC04", 1.4, "zakrytie_t")
    t = tekst_karty()
    assert "Попытки № 1391–1410 (10 вариантов × 2 столбца)" in t and '"bez_luchshih_dnej": 3' in t and "`popytka_nachalo` 1391" in t


@pytest.mark.parametrize("hid", CHLENY)
def test_chlen_raven_obrazcu_plyus_pole(hid):
    assert sverit_chlen(hid, zag(hid)) == []
    obr, pole, znach = izmenenie_chlena(hid)
    o, j = zag(obr), zag(hid)
    for s in ("S1", "S2"):
        a, b = copy.deepcopy(j[s]), copy.deepcopy(o[s])
        assert a != b, (hid, s)
        if pole == "trend.rezhim":
            assert a.pop("trend") == {"rezhim": "net"} and b.pop("trend")["rezhim"] == "po_trendu"
        else:
            blok, kl = pole.split(".")
            assert a[blok].pop(kl) == znach and b[blok].pop(kl) != znach
        assert a == b, (hid, s)


def test_ili_u_bc01_bc02_kak_ar01():
    for hid in ("BC01", "BC02"):
        assert zag(hid)["S1"]["razryv_otkr"]["ili"] == zag("AR01")["S1"]["razryv_otkr"]["ili"]
        assert "ili" not in zag(hid)["S2"]["razryv_otkr"]


@pytest.mark.parametrize("hid", SBORKI)
def test_sborka_ravna_tablice(hid):
    assert sverit_sborku(hid, zag(hid), sostavy()) == [], hid


def test_ves_tretx_polnaya_tochnost():
    for sid in ("S1", "S2"):
        ves = [c["ves"] for c in zag("BC05")["sborka"][sid][:3]]
        assert ves == [1 / 3] * 3 and sum(ves) == pytest.approx(1.0, abs=1e-15)


@pytest.mark.parametrize("hid", SBORKI)
def test_zagruzchik_chitaet_sborku(hid):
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


def test_heshi_razlichny():
    h = {g: sz.hesh(sz.zagruzit(VAR / f"{g}.json")) for g in SBORKI}
    assert len(set(h.values())) == 6, sorted(h.items())
    hj = {g: sz.hesh_json(VAR / f"{g}.json") for g in VSE}
    assert len(set(hj.values())) == 10
    for baza in ("AR01", "AY06", "AZ04", "AZ06"):
        assert sz.hesh_json(VAR / f"{baza}.json") not in hj.values()


def test_spisok_karty_desyat():
    spisok = json.loads((VAR / "KARTOCHKA_51.json").read_text(encoding="utf-8"))
    assert spisok == {"karta": 51, "varianty": VSE, "popytka_nachalo": 1391,
                      "opredelenie": "s_dividendami", "shkala": "kalendarnaya", "bez_luchshih_dnej": 3}
    for hid in spisok["varianty"]:
        assert sz.hesh_json(VAR / f"{hid}.json")


def test_tolkovaniya_zapisany():
    t = TOLK.read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(485, 485 + len(nomera))) and len(nomera) >= 6
    for tema in ("`razryv_otkr.okno`", "`ili`", "`vhod.okno`", "`trend`", "`net`", "J09", "`sborka_ansambl`", "`sborka_okno100`",
                 "`sborka_bez_trenda`", "BC01.json` … `BC10.json", "`KARTOCHKA_51.json`", "Р1–Р484", "1391", "0.3333333333333333", "`maks_signalov`",
                 "«вес после убытка»", "независим", "`zakrytie_t`", "`otkrytie_t1`", "≥ 2022 не читались", "kand.py", "9051"):
        assert tema in t, tema


def test_myutanty_pojmany():
    rows = sostavy()
    cases_chlen = [
        ("BC01", lambda m: m["S1"]["razryv_otkr"].__setitem__("okno", 20), ["S1"]),
        ("BC01", lambda m: m["S2"]["razryv_otkr"].__setitem__("okno", 30), ["S2"]),
        ("BC02", lambda m: m["S2"]["razryv_otkr"].__setitem__("okno", 15), ["S2"]),
        ("BC02", lambda m: m["S1"]["razryv_otkr"]["ili"].__setitem__("okno", 30), ["S1"]),
        ("BC03", lambda m: m["S1"]["vhod"].__setitem__("okno", 50), ["S1"]),
        ("BC03", lambda m: m["S2"]["vhod"].__setitem__("porog", 2.0), ["S2"]),
        ("BC04", lambda m: m["S1"].__setitem__("trend", {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False}), ["S1"]),
        ("BC04", lambda m: m["S2"].pop("rynok"), ["S2"]),
        ("BC04", lambda m: m.__setitem__("semejstvo", "razryv_zapas_ves"), ["semejstvo"]),
    ]
    for hid, mut, want in cases_chlen:
        m = copy.deepcopy(zag(hid))
        assert sverit_chlen(hid, m) == []
        mut(m)
        assert sverit_chlen(hid, m) == want, (hid, want)
    sb = lambda sid, n, k, v: (lambda x: x["sborka"][sid][n].__setitem__(k, v))
    top = lambda k, v: (lambda x: x.__setitem__(k, v))
    cases = [
        ("BC05", sb("S1", 0, "ves", 0.33), ["S1"]), ("BC05", sb("S2", 2, "ves", 0.5), ["S2"]),
        ("BC05", sb("S1", 1, "ispolnenie", "zakrytie_t"), ["S1"]), ("BC06", sb("S2", 3, "ispolnenie", "otkrytie_t1"), ["S2"]),
        ("BC06", lambda x: x["sborka"]["S1"].pop(2), ["S1"]), ("BC07", sb("S1", 3, "ves", 0.7), ["S1"]),
        ("BC07", sb("S2", 3, "variant", "BC04"), ["S2"]), ("BC08", sb("S1", 2, "ves", 1.4), ["S1"]),
        ("BC09", sb("S2", 2, "variant", "AY06"), ["S2"]), ("BC10", sb("S1", 1, "ves", 0.7), ["S1"]),
        ("BC10", sb("S2", 0, "ispolnenie", "zakrytie_t"), ["S2"]), ("BC05", sb("S1", 3, "strategiya", "S2"), ["S1"]),
        ("BC07", top("semejstvo", "sborka_ansambl"), ["semejstvo"]), ("BC09", top("semejstvo", "sborka_okno100"), ["semejstvo"]),
        ("BC06", top("id", "BC05"), ["id"]), ("BC08", top("dividendy", True), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit_sborku(hid, m, rows) == []
        mut(m)
        assert sverit_sborku(hid, m, rows) == want, (hid, want)
