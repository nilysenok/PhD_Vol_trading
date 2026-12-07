"""K15, круг 3, G1: 26 карточек `varianty/C01.json … C26.json` читаются загрузчиком и равны строкам таблицы `KARTOCHKA_3.md` и её разделу «Общие» поле за полем.
Ожидание строится из текста карточки отдельно от генератора JSON: строки разбираются регулярными выражениями, ссылки «B29 + …», «C11 + время 5», «C13 с окном 10»,
«C12, обе стороны», «A02 (…) + …» раскрываются, числа раздела «Общие» читаются из его текста. Мутанты: подмена числа, стороны, ТФ, базы, дивидендов, серии, режима волатильности ловятся."""
import copy
import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_3.md"
VAR = DOC / "varianty"
OGOV_1D = "дневной вариант: см. оговорку KARTOCHKA_3"
IDS = [f"C{i:02d}" for i in range(1, 27)]
OSNOVA = re.compile(r"окно (\d+), порог (\d+(?:,\d+)?), (без тренда|тренд 200), к средней(?: \+ время (\d+))?")


def chislo(s):
    return float(s.replace(",", "."))


def stroki():
    """{id: {sem, tfs, tfv, izm}} по таблице «Варианты»."""
    r = {}
    for ln in KARTA.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\| (C\d\d) \| (\S+) \| (\S+) / (\S+) \| (.*) \|$", ln)
        if m:
            r[m[1]] = dict(sem=m[2], tfs=m[3], tfv=m[4], izm=m[5])
    return r


def obshchee():
    t = KARTA.read_text(encoding="utf-8")
    razd = t.split("## Общие для всех вариантов")[1].split("## Варианты")[0]
    g = lambda pat: re.search(pat, razd).groups()
    z, = g(r"S1 — порог \|z\|, выход \|z\| < (\d+(?:,\d+)?)")
    tr_okno, = g(r"`po_trendu` 1d (\d+)")
    atr, = g(r"`atr_okno` (\d+)")
    assert "«B29» =" in razd
    b29 = OSNOVA.search(razd.split("«B29» =")[1])
    assert b29
    assert "S2 — k полосы, выход — пересечение средней" in razd and "сила — S1 `z`, S2 `vyhod`" in razd and "`vyhod.max_bar = n`" in razd
    assert "сессии — основная" in razd and "только длинные" in razd and "параметры постоянные" in razd
    assert "`vhod.baza = cena`" in razd and "`dividendy = false`" in razd
    return dict(s1_z=chislo(z), trend_okno=int(tr_okno), atr_okno=int(atr), b29=b29)


def osnova(m, otn):
    return dict(okno=int(m[1]), porog=chislo(m[2]), trend=m[3] == "тренд 200", vremya=int(m[4]) if m[4] else None,
                rynok=False, stop=None, serija=None, vmin=None, vmax=None, n_sil=None, obe=False, otn=otn, div=False)


def priznaki(vid, rows, o):
    """Признаки варианта по тексту таблицы, ссылки на другие строки раскрываются."""
    izm = rows[vid]["izm"]
    m = re.match(r"^(B29|C\d\d)\b(.*)$", izm)
    rest = None
    if m:
        f = osnova(o["b29"], False) if m[1] == "B29" else priznaki(m[1], rows, o)
        rest = m[2]
    elif m := re.match(r"^A02 \((.*?)\)(.*)$", izm):           # «A02 (день, длинные, окно 20, порог 2,0, без тренда, к средней) + …»
        mm = OSNOVA.search(m[1])
        assert mm and "длинные" in m[1] and "день" in m[1]
        f = osnova(mm, False)
        rest = m[2]
    else:
        mm = OSNOVA.search(izm)
        assert mm, (vid, izm)
        f = osnova(mm, "относительно индекса" in izm)
        if f["otn"]:
            assert "`vhod.baza = otnositelno_indeksa`" in izm or "относительно индекса," in izm
        assert re.sub(r"относительно индекса(?: \(`vhod\.baza = otnositelno_indeksa`\))?, |" + OSNOVA.pattern, "", izm).strip(" ,") == "", (vid, izm)
    if rest is not None:
        rest = rest.strip()
        for x in re.finditer(r"\+ время (\d+)", rest):
            f["vremya"] = int(x[1])
        for x in re.finditer(r"с окном (\d+)", rest):
            f["okno"] = int(x[1])
        for x in re.finditer(r"с порогом (\d+(?:,\d+)?)", rest):
            f["porog"] = chislo(x[1])
        for x in re.finditer(r"обе стороны", rest):
            f["obe"] = True
        for x in re.finditer(r"три красных бара подряд \(`dop\.serija \{n (\d+), k (\d+)\}`\)", rest):
            f["serija"] = (int(x[1]), int(x[2]))
        for x in re.finditer(r"`dop\.rezhim_vol_(min|max) = ([\d.]+)`", rest):
            f["v" + x[1]] = float(x[2])
        for x in re.finditer(r"рынок `vyshe` 1d (\d+)", rest):
            assert int(x[1]) == 200
            f["rynok"] = True
        for x in re.finditer(r"(\d+) сильнейших(?: \(`n_sil = (\d+)`\))?", rest):
            assert x[2] is None or x[2] == x[1]
            f["n_sil"] = int(x[1])
        for x in re.finditer(r"стоп (\d+) ATR", rest):
            f["stop"] = float(x[1])
        for x in re.finditer(r"`dividendy = true`", rest):
            f["div"] = True
        ostatok = re.sub(r"\+ время \d+|с окном \d+|с порогом \d+(?:,\d+)?|, обе стороны|\+ три красных бара подряд \(`dop\.serija \{n \d+, k \d+\}`\)|"
                         r"\+ `dop\.rezhim_vol_(?:min|max) = [\d.]+`|\+ рынок `vyshe` 1d \d+|\+ \d+ сильнейших(?: \(`n_sil = \d+`\))?|\+ стоп \d+ ATR|\+ `dividendy = true`", "", rest)
        assert ostatok.strip(" ,") == "", (vid, rest, ostatok)
    return f


def ozhidaemoe(sid, tfs, tfv, f, o):
    vh = {"okno": f["okno"], "porog": f["porog"], "razvorot": False, "baza": "otnositelno_indeksa" if f["otn"] else "cena"}
    d = {"tf_signala": tfs, "tf_vhoda": tfv, "sessii": "osnovnaya", "napravleniya": "obe" if f["obe"] else "dlinnye", "vhod": vh}
    d["trend"] = {"rezhim": "po_trendu", "tf": "1d", "okno": o["trend_okno"], "naklon": False} if f["trend"] else {"rezhim": "net"}
    if f["rynok"]:
        d["rynok"] = {"rezhim": "vyshe", "tf": "1d", "okno": 200}
    dop = {}
    if f["serija"]:
        dop["serija"] = {"n": f["serija"][0], "k": f["serija"][1]}
    if f["vmin"] is not None:
        dop["rezhim_vol_min"] = f["vmin"]
    if f["vmax"] is not None:
        dop["rezhim_vol_max"] = f["vmax"]
    if dop:
        d["dop"] = dop
    y = {"srednyaya": {"tip": "z", "z": o["s1_z"]} if sid == "S1" else {"tip": "peresechenie"}, "atr_okno": o["atr_okno"], "pauza": 0}
    if f["vremya"]:
        y["max_bar"] = f["vremya"]
    if f["stop"]:
        y["stop_atr"] = f["stop"]
    d["vyhod"] = y
    if f["n_sil"]:
        d["otbor"] = {"n_sil": f["n_sil"], "sila": "z" if sid == "S1" else "vyhod"}
    d["parametry"] = {"rezhim": "postoyannye"}
    return d


def zagruzit_json(vid):
    return json.loads((VAR / f"{vid}.json").read_text(encoding="utf-8"))


def sverit(vid, j, rows, o):
    """Список расхождений карточки j с ожиданием по строке таблицы (пусто — равны)."""
    f = priznaki(vid, rows, o)
    r = rows[vid]
    bad = []
    if j.get("id") != vid or j.get("semejstvo") != r["sem"]:
        bad.append("id/semejstvo")
    if j.get("ogovorka") != ("" if vid in ("C19", "C20") else OGOV_1D):
        bad.append("ogovorka")
    op = j.get("opisanie", "")
    if vid not in op or f"ТФ сигнала {r['tfs']}" not in op or f"ТФ входа {r['tfv']}" not in op or r["izm"] not in op:
        bad.append("opisanie")
    if j.get("dividendy") is not f["div"]:
        bad.append("dividendy")
    for sid in ("S1", "S2"):
        if j.get(sid) != ozhidaemoe(sid, r["tfs"], r["tfv"], f, o):
            bad.append(sid)
    if set(j) != {"id", "opisanie", "semejstvo", "ogovorka", "dividendy", "S1", "S2"}:
        bad.append("klyuchi")
    return bad


def test_tablica_26_strok_i_obshchee_chitaetsya():
    rows = stroki()
    assert list(rows) == IDS
    o = obshchee()
    assert (o["s1_z"], o["trend_okno"], o["atr_okno"]) == (0.5, 200, 14)
    assert tuple(o["b29"].groups()) == ("20", "2,0", "тренд 200", "5")
    # ТФ: C19 — 1h, C20 — 4h, остальные дневные
    assert {v: (r["tfs"], r["tfv"]) for v, r in rows.items() if (r["tfs"], r["tfv"]) != ("1d", "1d")} == {"C19": ("1h", "1h"), "C20": ("4h", "4h")}


@pytest.mark.parametrize("vid", IDS)
def test_kartochka_ravna_stroke_tablicy_i_gruzitsya(vid):
    rows = stroki()
    o = obshchee()
    j = zagruzit_json(vid)
    assert sverit(vid, j, rows, o) == [], vid
    v = variant.zagruzit(VAR / f"{vid}.json")               # загрузчик принимает: допустимые значения, нет лишних ключей
    assert v.id == vid and v.semejstvo == rows[vid]["sem"]
    f = priznaki(vid, rows, o)
    assert v.dividendy is f["div"]
    for p in (v.S1, v.S2):
        assert p.tf_signala == rows[vid]["tfs"] and p.tf_vhoda == rows[vid]["tfv"]
        assert (p.vhod.okno, p.vhod.porog) == (f["okno"], f["porog"])
        assert p.parametry.rezhim == "postoyannye" and p.sessii == "osnovnaya"
        assert (p.vhod.baza == "otnositelno_indeksa") is f["otn"]
        assert p.vyhod.max_bar == f["vremya"]


def test_osobye_stroki():
    """Точечные проверки против таблицы и пар «с дивидендами — без» (не только через общий разбор)."""
    zag = lambda vid: variant.zagruzit(VAR / f"{vid}.json")
    for vid, (okno, porog, vremya) in {"C01": (5, 1.5, None), "C02": (5, 1.5, 5), "C03": (10, 2.0, 5), "C04": (10, 2.0, 3)}.items():
        v = zag(vid)
        assert (v.S1.vhod.okno, v.S1.vhod.porog, v.S1.vyhod.max_bar, v.S2.vhod.okno, v.S2.vhod.porog, v.S2.vyhod.max_bar) == (okno, porog, vremya, okno, porog, vremya)
        assert v.S1.trend.rezhim == v.S2.trend.rezhim == "po_trendu" and v.S1.trend.okno == 200
    v = zag("C05")
    assert (v.S1.dop.serija.n, v.S1.dop.serija.k, v.S2.dop.serija.n, v.S2.dop.serija.k) == (3, 3, 3, 3)
    assert (zag("C06").S1.dop.rezhim_vol_min, zag("C06").S2.dop.rezhim_vol_min, zag("C06").S1.dop.rezhim_vol_max) == (1.2, 1.2, None)
    assert (zag("C07").S1.dop.rezhim_vol_max, zag("C07").S2.dop.rezhim_vol_max, zag("C07").S1.dop.rezhim_vol_min) == (1.0, 1.0, None)
    for vid in ("C08", "C18"):
        v = zag(vid)
        assert (v.S1.rynok.rezhim, v.S1.rynok.tf, v.S1.rynok.okno, v.S2.rynok.rezhim) == ("vyshe", "1d", 200, "vyshe")
    for vid in ("C09", "C17"):
        v = zag(vid)
        assert (v.S1.otbor.n_sil, v.S1.otbor.sila, v.S2.otbor.n_sil, v.S2.otbor.sila) == (3, "z", 3, "vyhod")
    v = zag("C10")
    assert (v.S1.vyhod.stop_atr, v.S2.vyhod.stop_atr, v.S1.vyhod.cel_atr, v.S1.vyhod.atr_okno) == (3.0, 3.0, None, 14)
    for vid in ("C11", "C12", "C16"):
        v = zag(vid)
        assert v.S1.trend.rezhim == v.S2.trend.rezhim == "net"
    assert (zag("C11").S1.vyhod.max_bar, zag("C12").S1.vyhod.max_bar) == (None, 5)
    assert replace(zag("C12").S1, napravleniya="obe") == zag("C16").S1 and replace(zag("C12").S2, napravleniya="obe") == zag("C16").S2
    assert (zag("C16").S1.napravleniya, zag("C16").S2.napravleniya) == ("obe", "obe")
    c13 = zag("C13")
    assert (c13.S1.vhod.baza, c13.S1.trend.rezhim, c13.S1.trend.okno, c13.S1.vyhod.max_bar) == ("otnositelno_indeksa", "po_trendu", 200, 5)
    for vid, izm in {"C14": dict(vhod=replace(c13.S1.vhod, okno=10)), "C15": dict(vhod=replace(c13.S1.vhod, okno=50)),
                     "C21": dict(vhod=replace(c13.S1.vhod, porog=2.5))}.items():
        assert zag(vid).S1 == replace(c13.S1, **izm), vid
    assert zag("C17").S1 == replace(c13.S1, otbor=replace(c13.S1.otbor, n_sil=3))
    assert zag("C18").S1 == replace(c13.S1, rynok=replace(c13.S1.rynok, rezhim="vyshe", okno=200))
    assert zag("C22").S1 == replace(c13.S1, dop=replace(c13.S1.dop, rezhim_vol_min=1.2))
    v = zag("C19")
    assert (v.S1.tf_signala, v.S1.tf_vhoda, v.S1.vhod.okno, v.S1.vhod.porog, v.S1.vyhod.max_bar, v.S2.vyhod.max_bar, v.S1.trend.tf, v.S1.trend.okno) == ("1h", "1h", 20, 2.5, 9, 9, "1d", 200)
    v = zag("C20")
    assert (v.S1.tf_signala, v.S1.tf_vhoda, v.S1.vhod.okno, v.S1.vhod.porog, v.S1.vyhod.max_bar, v.S2.vyhod.max_bar, v.S1.trend.tf, v.S1.trend.okno) == ("4h", "4h", 20, 2.0, 6, 6, "1d", 200)
    # пары «с дивидендами — без»: правила те же, отличается только `dividendy`
    for div, osn in (("C24", "C13"), ("C25", "C02")):
        a, b = zag(div), zag(osn)
        assert a.dividendy and not b.dividendy and a.S1 == b.S1 and a.S2 == b.S2, div
    b29, a02 = variant.zagruzit(VAR / "B29.json"), variant.zagruzit(VAR / "A02.json")
    assert zag("C23").dividendy and zag("C23").S1 == b29.S1 and zag("C23").S2 == b29.S2
    assert zag("C26").dividendy and zag("C26").S1 == a02.S1 and zag("C26").S2 == a02.S2
    assert all(zag(v).dividendy == (v in ("C23", "C24", "C25", "C26")) for v in IDS)
    # хэши всех 26 вариантов различны (в том числе у пар «с дивидендами — без»)
    hesh = {vid: variant.hesh(zag(vid)) for vid in IDS}
    assert len(set(hesh.values())) == 26
    assert variant.hesh(zag("C23")) != variant.hesh(b29)


def test_spisok_kartochki_kruga_3():
    k = json.loads((VAR / "KARTOCHKA_3.json").read_text(encoding="utf-8"))
    assert k == {"karta": 3, "varianty": IDS, "popytka_nachalo": 153}
    assert sorted(p.stem for p in VAR.glob("C[0-9][0-9].json")) == IDS


def test_myutanty_kartochki_pojmany():
    rows = stroki()
    o = obshchee()
    j = zagruzit_json("C13")
    assert sverit("C13", j, rows, o) == []
    m = copy.deepcopy(j); m["S1"]["vhod"]["baza"] = "cena"
    assert sverit("C13", m, rows, o) == ["S1"]
    m = copy.deepcopy(j); m["dividendy"] = True
    assert sverit("C13", m, rows, o) == ["dividendy"]
    m = copy.deepcopy(j); m["S2"]["vyhod"]["max_bar"] = 4
    assert sverit("C13", m, rows, o) == ["S2"]
    m = copy.deepcopy(j); m["S1"]["napravleniya"] = "obe"
    assert sverit("C13", m, rows, o) == ["S1"]
    m = copy.deepcopy(j); m["S1"]["tf_vhoda"] = "1h"
    assert sverit("C13", m, rows, o) == ["S1"]
    m = copy.deepcopy(j); m["S2"]["trend"] = {"rezhim": "net"}
    assert sverit("C13", m, rows, o) == ["S2"]
    m = copy.deepcopy(j); m["ogovorka"] = ""
    assert sverit("C13", m, rows, o) == ["ogovorka"]
    m = copy.deepcopy(j); m["S1"]["dop"] = {"rezhim_vol_min": 1.2}
    assert sverit("C13", m, rows, o) == ["S1"]
    m = zagruzit_json("C05"); m["S1"]["dop"]["serija"]["k"] = 2
    assert sverit("C05", m, rows, o) == ["S1"]
    m = zagruzit_json("C06"); m["S2"]["dop"] = {"rezhim_vol_max": 1.2}
    assert sverit("C06", m, rows, o) == ["S2"]
    m = zagruzit_json("C07"); m["S1"]["dop"]["rezhim_vol_max"] = 1.1
    assert sverit("C07", m, rows, o) == ["S1"]
    m = zagruzit_json("C10"); m["S1"]["vyhod"]["stop_atr"] = 2.0
    assert sverit("C10", m, rows, o) == ["S1"]
    m = zagruzit_json("C09"); m["S2"]["otbor"]["sila"] = "z"
    assert sverit("C09", m, rows, o) == ["S2"]
    m = zagruzit_json("C08"); del m["S1"]["rynok"]
    assert sverit("C08", m, rows, o) == ["S1"]
    m = zagruzit_json("C01"); m["S1"]["vhod"]["porog"] = 2.0
    assert sverit("C01", m, rows, o) == ["S1"]
    m = zagruzit_json("C14"); m["S2"]["vhod"]["okno"] = 20
    assert sverit("C14", m, rows, o) == ["S2"]
    m = zagruzit_json("C16"); m["S2"]["napravleniya"] = "dlinnye"
    assert sverit("C16", m, rows, o) == ["S2"]
    m = zagruzit_json("C19"); m["S1"]["vhod"]["porog"] = 2.0
    assert sverit("C19", m, rows, o) == ["S1"]
    m = zagruzit_json("C20"); m["ogovorka"] = OGOV_1D
    assert sverit("C20", m, rows, o) == ["ogovorka"]
    m = zagruzit_json("C26"); m["dividendy"] = False
    assert sverit("C26", m, rows, o) == ["dividendy"]
    m = zagruzit_json("C26"); m["S1"]["trend"] = {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False}
    assert sverit("C26", m, rows, o) == ["S1"]
