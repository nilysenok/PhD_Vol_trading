"""K15-47 / K15-47b, круг 47: члены AY01–AY06 = J22 с одним полем карточки; сборки AY07–AY12 = таблицы `KARTOCHKA_47.md`
(AY05, AY06, AY11, AY12 — по «Дополнению до счёта»: порог входа вместо зеркала); загрузчик читает все двенадцать.
Зеркало в прежнем определении движком не выражается: `napravleniya = korotkie` только при блоке `razryv_otkr` (Р460) — тест фиксирует причину.
Ожидание строится из текста карточки, не из JSON. Счёта нет. Мутанты: подмена поля члена, веса, исполнения, состава."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import sborka_zagruzka as sz
from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_47.md"
TOLK = DOC / "KRUG_47_opredeleniya.md"
VAR = DOC / "varianty"
CHLENY = ["AY01", "AY02", "AY03", "AY04", "AY05", "AY06"]
SBORKI = ["AY07", "AY08", "AY09", "AY10", "AY11", "AY12"]
SEM = {"AY07": "sborka_srok", "AY08": "sborka_srok", "AY09": "sborka_rezhim", "AY10": "sborka_rezhim",
       "AY11": "sborka_porog", "AY12": "sborka_porog"}
SLUZH = {"id", "opisanie", "semejstvo", "ogovorka", "sborka"}


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", "."))


def tekst_karty():
    return KARTA.read_text(encoding="utf-8")


def izmeneniya():
    """{id: (путь поля, значение)} — из таблицы членов карточки (только строки, где изменение — одно числовое поле)."""
    t = tekst_karty().split("### Члены")[1].split("### Сборки")[0]
    r = {}
    for ln in t.split("\n"):
        k = kletki(ln) if re.match(r"^\| AY0[1-4] \|", ln) else None
        if k:
            m = re.match(r"`(\w+\.\w+)` ([\d,]+)$", k[1])
            assert m, k
            r[k[0]] = (m.group(1), chislo(m.group(2)))
    for ln in dopolnenie().split("\n"):  # AY05, AY06 в новом определении
        if re.match(r"^\| AY0[56] \|", ln):
            k = kletki(ln)
            m = re.match(r"член: J22 с `(\w+\.\w+)` ([\d,]+)$", k[1])
            assert m, k
            r[k[0]] = (m.group(1), chislo(m.group(2)))
    return r


def dopolnenie():
    return tekst_karty().split("## Дополнение до счёта")[1]


def sostavy():
    """{id: [(id, ves, ispolnenie)]} — из таблицы сборок: AR01 вес 1 `otkrytie_t1`; прочие — `zakrytie_t`."""
    t = tekst_karty().split("### Сборки")[1].split("\nФайлы —")[0]
    r = {}
    for ln in t.split("\n"):
        if re.match(r"^\| AY\d\d \|", ln):
            k = kletki(ln)
            chl = [("AR01", 1.0, "otkrytie_t1")]
            for ves, g in re.findall(r"([\d,]+) · (\w+)", k[2]):
                chl.append((g, chislo(ves), "zakrytie_t"))
            r[k[0]] = chl
    for ln in dopolnenie().split("\n"):  # AY11, AY12 в новом определении
        if re.match(r"^\| AY1[12] \|", ln):
            k = kletki(ln)
            m = re.match(r"сборка `sborka_porog`: AR01 \+ ([\d,]+) · (AY0[56])$", k[1])
            assert m, k
            r[k[0]] = [("AR01", 1.0, "otkrytie_t1"), (m.group(2), chislo(m.group(1)), "zakrytie_t")]
    return r


def zag(hid):
    return json.loads((VAR / f"{hid}.json").read_text(encoding="utf-8"))


def primenit(d, put, znach):
    blok, pole = put.split(".")
    for s in ("S1", "S2"):
        d[s][blok][pole] = znach


def sverit_chlen(hid, j, izm):
    """Список расхождений члена с «J22 + одно поле» из карточки. Пусто — равен."""
    ozhid = copy.deepcopy(zag("J22"))
    ozhid["id"] = hid
    primenit(ozhid, *izm[hid])
    bad = []
    for k in ("S1", "S2", "dividendy", "den"):
        if j.get(k) != ozhid[k]:
            bad.append(k)
    if j.get("id") != hid:
        bad.append("id")
    if j.get("semejstvo") != "indeks":
        bad.append("semejstvo")
    if "KARTOCHKA_47" not in j.get("opisanie", "") or hid not in j.get("opisanie", ""):
        bad.append("opisanie")
    if set(j) != set(ozhid):
        bad.append("lishnee")
    return bad


def sverit_sborku(hid, j, rows):
    bad = []
    if j.get("id") != hid:
        bad.append("id")
    if j.get("semejstvo") != SEM[hid]:
        bad.append("semejstvo")
    if "KARTOCHKA_47" not in j.get("opisanie", "") or hid not in j.get("opisanie", ""):
        bad.append("opisanie")
    if set(j) != SLUZH:
        bad.append("lishnee")
    for sid in ("S1", "S2"):
        ozhid = [{"variant": g, "strategiya": sid, "ves": w, "ispolnenie": e} for g, w, e in rows[hid]]
        if j.get("sborka", {}).get(sid) != ozhid:
            bad.append(sid)
    return bad


def test_tablicy_karty():
    izm, sb = izmeneniya(), sostavy()
    assert izm == {"AY01": ("vyhod.max_bar", 3.0), "AY02": ("vyhod.max_bar", 8.0), "AY03": ("dop.rezhim_vol_max", 0.8),
                   "AY04": ("dop.rezhim_vol_max", 1.2), "AY05": ("vhod.porog", 1.5), "AY06": ("vhod.porog", 2.5)}
    assert sorted(sb) == [f"AY{i:02d}" for i in range(7, 13)]
    assert sb["AY07"] == [("AR01", 1.0, "otkrytie_t1"), ("AY01", 0.35, "zakrytie_t")]
    assert sb["AY11"] == [("AR01", 1.0, "otkrytie_t1"), ("AY05", 0.35, "zakrytie_t")]
    assert sb["AY12"] == [("AR01", 1.0, "otkrytie_t1"), ("AY06", 0.35, "zakrytie_t")]
    t = tekst_karty()
    assert "Попытки № 1311–1334 (12 вариантов × 2 столбца)" in t and '"bez_luchshih_dnej": 3' in t and "`popytka_nachalo` 1311" in t


@pytest.mark.parametrize("hid", CHLENY)
def test_chlen_raven_j22_plus_pole(hid):
    assert sverit_chlen(hid, zag(hid), izmeneniya()) == [], hid
    j22 = zag("J22")
    put, znach = izmeneniya()[hid]
    blok, pole = put.split(".")
    for s in ("S1", "S2"):
        a, b = copy.deepcopy(zag(hid)[s]), copy.deepcopy(j22[s])
        assert a[blok][pole] == znach and b[blok][pole] != znach
        a[blok].pop(pole), b[blok].pop(pole)
        assert a == b, (hid, s)


@pytest.mark.parametrize("hid", SBORKI)
def test_sborka_ravna_tablice(hid):
    assert sverit_sborku(hid, zag(hid), sostavy()) == [], hid


@pytest.mark.parametrize("hid", SBORKI)
def test_zagruzchik_chitaet_i_chlen_togo_zhe_kruga(hid):
    rows = sostavy()[hid]
    sb = sz.zagruzit(VAR / f"{hid}.json")
    assert isinstance(sb, sz.Sborka) and sb.id == hid and len(sz.hesh(sb)) == 64
    for sid in ("S1", "S2"):
        assert [(c.variant.id, c.strategiya, c.ves, c.ispolnenie) for c in getattr(sb, sid)] == [(g, sid, w, e) for g, w, e in rows]
    chlen = rows[1][0]
    assert chlen in CHLENY and (VAR / f"{chlen}.json").exists()


def test_chleny_chitayutsya_i_heshi_razlichny():
    h = {g: sz.hesh(sz.zagruzit(VAR / f"{g}.json")) for g in CHLENY + SBORKI}
    assert len(set(h.values())) == 12, sorted(h.items())
    hj = {g: sz.hesh_json(VAR / f"{g}.json") for g in CHLENY + SBORKI}
    assert len(set(hj.values())) == 12
    for baza in ("J22", "AR01", "AX02"):
        assert sz.hesh(sz.zagruzit(VAR / f"{baza}.json")) not in h.values()


def test_zerkalo_ne_vyrazhaetsya():
    """Остановка Р460: короткая сторона J22-образной карточки не загружается; файлов зеркала и списка нет."""
    d = copy.deepcopy(zag("J22"))
    d["id"] = "T"
    for s in ("S1", "S2"):
        d[s]["napravleniya"] = "korotkie"
        d[s]["rynok"]["rezhim"] = "nizhe"
    with pytest.raises(variant.VariantOshibka, match="korotkie только при блоке razryv_otkr"):
        variant.iz_slovarya(d)
    for h in ("AY05", "AY06"):  # в новом определении — длинные, не зеркало
        for s in ("S1", "S2"):
            assert zag(h)[s]["napravleniya"] == "dlinnye" and zag(h)[s]["rynok"]["rezhim"] == "vyshe"


def test_spisok_karty_dvenadcat():
    spisok = json.loads((VAR / "KARTOCHKA_47.json").read_text(encoding="utf-8"))
    assert spisok == {"karta": 47, "varianty": [f"AY{i:02d}" for i in range(1, 13)], "popytka_nachalo": 1311,
                      "opredelenie": "s_dividendami", "shkala": "kalendarnaya", "bez_luchshih_dnej": 3}
    for hid in spisok["varianty"]:
        assert (VAR / f"{hid}.json").exists()
        assert sz.hesh_json(VAR / f"{hid}.json")


def test_tolkovaniya_zapisany():
    t = TOLK.read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(460, 460 + len(nomera))) and len(nomera) >= 7
    for tema in ("`vhod.porog`", "`sborka_porog`", "Дополнение до счёта", "К-043", "`KARTOCHKA_47.json`", "AY01.json` … `AY12.json","СТОП", "AY05", "AY06", "AY11", "AY12", "razryv_otkr", "korotkie", "otnositelno_indeksa", "rynok.rezhim = nizhe","Р1–Р459", "1311",
                 "K61b", "AX02", "`sborka_srok`", "`sborka_rezhim`", "≥ 2022 не читались", "kand.py", "`zakrytie_t`", "`otkrytie_t1`"):
        assert tema in t, tema


def test_myutanty_pojmany():
    izm, rows = izmeneniya(), sostavy()
    for hid in CHLENY:
        m = copy.deepcopy(zag(hid))
        assert sverit_chlen(hid, m, izm) == []
    m = copy.deepcopy(zag("AY01"))
    m["S2"]["vyhod"]["max_bar"] = 5
    assert sverit_chlen("AY01", m, izm) == ["S2"]
    m = copy.deepcopy(zag("AY03"))
    m["S1"]["dop"]["rezhim_vol_max"] = 1.0
    assert sverit_chlen("AY03", m, izm) == ["S1"]
    m = copy.deepcopy(zag("AY04"))
    m["S1"]["napravleniya"] = "obe"
    assert sverit_chlen("AY04", m, izm) == ["S1"]
    m = copy.deepcopy(zag("AY02"))
    m["S2"]["rynok"]["rezhim"] = "nizhe"
    assert sverit_chlen("AY02", m, izm) == ["S2"]
    for a, b in (("AY01", "AY02"), ("AY03", "AY04"), ("AY05", "AY06")):
        assert sverit_chlen(a, zag(b), izm) != []
    m = copy.deepcopy(zag("AY05"))
    m["S2"]["vhod"]["porog"] = 2.0
    assert sverit_chlen("AY05", m, izm) == ["S2"]
    m = copy.deepcopy(zag("AY06"))
    m["S1"]["vhod"]["porog"] = 1.5
    assert sverit_chlen("AY06", m, izm) == ["S1"]
    m = copy.deepcopy(zag("AY05"))
    m["S1"]["napravleniya"] = "korotkie"
    assert sverit_chlen("AY05", m, izm) == ["S1"]
    top = lambda k, v: (lambda x: x.__setitem__(k, v))
    sb = lambda sid, n, k, v: (lambda x: x["sborka"][sid][n].__setitem__(k, v))
    cases = [
        ("AY07", sb("S1", 1, "ves", 0.45), ["S1"]), ("AY08", sb("S2", 0, "ves", 0.955), ["S2"]), ("AY09", sb("S1", 1, "variant", "AY04"), ["S1"]),
        ("AY10", sb("S2", 1, "variant", "AY03"), ["S2"]), ("AY07", sb("S1", 1, "ispolnenie", "otkrytie_t1"), ["S1"]),
        ("AY08", sb("S2", 0, "ispolnenie", "zakrytie_t"), ["S2"]), ("AY09", sb("S1", 1, "strategiya", "S2"), ["S1"]),
        ("AY10", lambda x: x["sborka"]["S2"].pop(), ["S2"]), ("AY07", top("semejstvo", "sborka_rezhim"), ["semejstvo"]),
        ("AY09", top("semejstvo", "sborka_srok"), ["semejstvo"]), ("AY11", sb("S1", 1, "variant", "AY06"), ["S1"]),
        ("AY12", sb("S2", 1, "ves", 0.25), ["S2"]), ("AY11", lambda x: x["sborka"]["S1"].append(dict(x["sborka"]["S1"][1], variant="J22")), ["S1"]),
        ("AY12", top("semejstvo", "sborka_srok"), ["semejstvo"]), ("AY08", top("id", "AY07"), ["id"]), ("AY07", top("dividendy", True), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit_sborku(hid, m, rows) == []
        mut(m)
        assert sverit_sborku(hid, m, rows) == want, (hid, want)
