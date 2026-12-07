"""K15, круг 4, G1: 24 карточки `varianty/D01.json … D24.json` читаются загрузчиком и равны таблицам `KARTOCHKA_4.md` и её разделу «Общие» поле за полем.
Ожидание строится из текста карточки отдельно от генератора JSON: строки таблицы сетки и таблицы «по одному изменению к C15» разбираются регулярными выражениями,
«C15» раскрывается из текста раздела «Общие», числа общих правил читаются из его текста. Мутанты: подмена окна, порога, времени, базы, выхода, сторон, тренда,
сетки отбора, дивидендов — ловятся."""
import copy
import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_4.md"
VAR = DOC / "varianty"
OGOV = "дневной вариант: см. оговорку KARTOCHKA_4"
IDS = [f"D{i:02d}" for i in range(1, 25)]
OSNOVA = re.compile(r"окно (\d+), порог (\d+(?:,\d+)?), (без тренда|тренд 200), к средней(?: \+ время (\d+))?")


def chislo(s):
    return float(s.replace(",", "."))


def stroki():
    """{id: {sem, izm}}: сетка — «окно n, порог p, время t» из столбцов, остальные — текст столбца «правила»."""
    t = KARTA.read_text(encoding="utf-8")
    sem_setka = re.search(r"Сетка \(семейство `(\w+)`\)", t)[1]
    r = {}
    for ln in t.splitlines():
        m = re.match(r"^\| (D\d\d) \| (\d+) \| (\d+(?:,\d+)?) \| (\d+) \|$", ln)
        if m:
            r[m[1]] = dict(sem=sem_setka, izm=f"окно {m[2]}, порог {m[3]}, время {m[4]}", setka=True)
            continue
        m = re.match(r"^\| (D\d\d) \| (\S+) \| (.*) \|$", ln)
        if m:
            r[m[1]] = dict(sem=m[2], izm=m[3], setka=False)
    return r


def obshchee():
    t = KARTA.read_text(encoding="utf-8")
    razd = t.split("## Общие для всех вариантов")[1].split("## Варианты")[0]
    g = lambda pat: re.search(pat, razd).groups()
    z, = g(r"S1 — порог \|z\|, выход \|z\| < (\d+(?:,\d+)?)")
    tr_okno, = g(r"`po_trendu` 1d (\d+)")
    atr, = g(r"`atr_okno` (\d+)")
    for s in ("День (1d / 1d); только длинные", "`vhod.baza = otnositelno_indeksa`", "S2 — k полосы, выход — пересечение средней",
              "тренд — `po_trendu` 1d 200 по цене бумаги", "`vyhod.max_bar = n`", "параметры постоянные", "сила — S1 `z`, S2 `vyhod`", "`dividendy = false`"):
        assert s in razd, s
    assert "по ряду «бумага / индекс»" in razd
    c15 = OSNOVA.search(razd.split("«C15» =")[1])
    assert c15 and c15[3] == "тренд 200"
    return dict(s1_z=chislo(z), trend_okno=int(tr_okno), atr_okno=int(atr), c15=c15)


def baza(m, **kw):
    f = dict(okno=int(m[1]), porog=chislo(m[2]), trend=m[3] == "тренд 200", vremya=int(m[4]) if m[4] else None,
             rynok=False, stop=None, vmax=None, n_sil=None, obe=False, div=False, tip="z", otbor=None, spravochnyj=False)
    f.update(kw)
    return f


def priznaki(vid, rows, o):
    """Признаки варианта по тексту таблиц."""
    r = rows[vid]
    izm = r["izm"]
    if r["setka"]:
        m = re.match(r"^окно (\d+), порог (\d+(?:,\d+)?), время (\d+)$", izm)
        return baza(OSNOVA.match(f"окно {m[1]}, порог {m[2]}, тренд 200, к средней + время {m[3]}"))
    if m := re.match(r"^C15\b(.*)$", izm):
        f = baza(o["c15"])
        rest = m[1]
        ost = rest
        for x in re.finditer(r" без фильтра тренда \(`trend\.rezhim = net`\)", rest):
            f["trend"] = False
            ost = ost.replace(x[0], "")
        for x in re.finditer(r" \+ рынок `vyshe` 1d (\d+)", rest):
            assert int(x[1]) == 200
            f["rynok"] = True
            ost = ost.replace(x[0], "")
        for x in re.finditer(r" \+ (\d+) сильнейших \(`n_sil = (\d+)`\)", rest):
            assert x[1] == x[2]
            f["n_sil"] = int(x[1])
            ost = ost.replace(x[0], "")
        for x in re.finditer(r" \+ стоп (\d+) ATR", rest):
            f["stop"] = float(x[1])
            ost = ost.replace(x[0], "")
        for x in re.finditer(r", выход только по времени (\d+) \(`srednyaya\.tip = net`, `max_bar = (\d+)`\)", rest):
            assert x[1] == x[2]
            f["tip"] = "net"
            f["vremya"] = int(x[1])
            ost = ost.replace(x[0], "")
        for x in re.finditer(r" \+ `dop\.rezhim_vol_max = ([\d.]+)`", rest):
            f["vmax"] = float(x[1])
            ost = ost.replace(x[0], "")
        for x in re.finditer(r", обе стороны \(длинные выше 200-дневной средней цены, короткие ниже\)", rest):
            f["obe"] = True
            ost = ost.replace(x[0], "")
        for x in re.finditer(r" \+ `dividendy = true` — справочный", rest):
            f["div"] = True
            f["spravochnyj"] = True
            ost = ost.replace(x[0], "")
        assert ost == "", (vid, rest, ost)
        return f
    if m := re.match(r"^окно (\d+), порог (\d+(?:,\d+)?), (\d+) сильнейших \(`n_sil = (\d+)`\), тренд 200, к средней \+ время (\d+)$", izm):
        assert m[3] == m[4]
        return baza(OSNOVA.match(f"окно {m[1]}, порог {m[2]}, тренд 200, к средней + время {m[5]}"), n_sil=int(m[3]))
    if m := re.match(r"^тренд 200, время (\d+); параметры `odni_na_vse`: сетка окно \{([\d, ]+)\} × порог \{([\d,; ]+)\}, критерий `(\w+)`, "
                     r"окно (\d+) лет \(период показателей (\d{4})–(\d{4})\)$", izm):
        okna = [int(x) for x in m[2].split(",")]
        porogi = [chislo(x) for x in m[3].split(";")]
        # базовые значения: окно — первое значение сетки, порог — 2,0 (середина сетки); год торгуется комбинацией из сетки, база в выбор не входит (Р60)
        f = baza(OSNOVA.match(f"окно {okna[0]}, порог {str(porogi[1]).replace('.', ',')}, тренд 200, к средней + время {m[1]}"))
        f["otbor"] = {"setka": {"vhod.okno": okna, "vhod.porog": porogi}, "kriterij": m[4], "okno_let": int(m[5]), "period": (m[6], m[7])}
        return f
    raise AssertionError((vid, izm))


def ozhidaemoe(sid, f, o):
    vh = {"okno": f["okno"], "porog": f["porog"], "razvorot": False, "baza": "otnositelno_indeksa"}
    d = {"tf_signala": "1d", "tf_vhoda": "1d", "sessii": "osnovnaya", "napravleniya": "obe" if f["obe"] else "dlinnye", "vhod": vh}
    d["trend"] = {"rezhim": "po_trendu", "tf": "1d", "okno": o["trend_okno"], "naklon": False} if f["trend"] else {"rezhim": "net"}
    if f["rynok"]:
        d["rynok"] = {"rezhim": "vyshe", "tf": "1d", "okno": 200}
    if f["vmax"] is not None:
        d["dop"] = {"rezhim_vol_max": f["vmax"]}
    if f["tip"] == "net":
        sr = {"tip": "net"}
    else:
        sr = {"tip": "z", "z": o["s1_z"]} if sid == "S1" else {"tip": "peresechenie"}
    y = {"srednyaya": sr, "atr_okno": o["atr_okno"], "pauza": 0}
    if f["vremya"]:
        y["max_bar"] = f["vremya"]
    if f["stop"]:
        y["stop_atr"] = f["stop"]
    d["vyhod"] = y
    if f["n_sil"]:
        d["otbor"] = {"n_sil": f["n_sil"], "sila": "z" if sid == "S1" else "vyhod"}
    ot = f["otbor"]
    d["parametry"] = ({"rezhim": "odni_na_vse", "setka": ot["setka"], "kriterij": ot["kriterij"], "okno_let": ot["okno_let"]} if ot else {"rezhim": "postoyannye"})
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
    if j.get("ogovorka") != OGOV:
        bad.append("ogovorka")
    op = j.get("opisanie", "")
    if vid not in op or "ТФ сигнала 1d" not in op or "ТФ входа 1d" not in op or r["izm"] not in op:
        bad.append("opisanie")
    if j.get("dividendy") is not f["div"]:
        bad.append("dividendy")
    for sid in ("S1", "S2"):
        if j.get(sid) != ozhidaemoe(sid, f, o):
            bad.append(sid)
    if set(j) != {"id", "opisanie", "semejstvo", "ogovorka", "dividendy", "S1", "S2"}:
        bad.append("klyuchi")
    return bad


def test_tablicy_24_stroki_i_obshchee_chitaetsya():
    rows = stroki()
    assert list(rows) == IDS
    o = obshchee()
    assert (o["s1_z"], o["trend_okno"], o["atr_okno"]) == (0.5, 200, 14)
    assert tuple(o["c15"].groups()) == ("50", "2,0", "тренд 200", "5")
    assert [v for v, r in rows.items() if r["setka"]] == IDS[:14]
    assert {r["sem"] for v, r in rows.items() if r["setka"]} == {"1d_otn"}
    assert {v: r["sem"] for v, r in rows.items() if r["sem"] != "1d_otn"} == {"D18": "1d_otn_rang", "D22": "1d_otn_obe", "D23": "1d_div", "D24": "1d_otn_otbor"}
    # сетка: 14 различных троек (окно, порог, время), из которой исключены C13 (20; 2,0; 5), C15 (50; 2,0; 5), C21 (20; 2,5; 5)
    troiki = {(priznaki(v, rows, o)["okno"], priznaki(v, rows, o)["porog"], priznaki(v, rows, o)["vremya"]) for v in IDS[:14]}
    assert len(troiki) == 14
    assert not troiki & {(20, 2.0, 5), (50, 2.0, 5), (20, 2.5, 5)}
    assert {t[0] for t in troiki} == {20, 50, 100} and {t[1] for t in troiki} == {1.5, 2.0, 2.5} and {t[2] for t in troiki} == {5, 10}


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
        assert (p.tf_signala, p.tf_vhoda, p.sessii) == ("1d", "1d", "osnovnaya")
        assert (p.vhod.okno, p.vhod.porog) == (f["okno"], f["porog"])
        assert p.vhod.baza == "otnositelno_indeksa"
        assert p.parametry.rezhim == ("odni_na_vse" if f["otbor"] else "postoyannye")
        assert p.vyhod.max_bar == f["vremya"]
        assert p.napravleniya == ("obe" if f["obe"] else "dlinnye")


def test_osobye_stroki():
    """Точечные проверки против таблицы и против C15 (не только через общий разбор)."""
    zag = lambda vid: variant.zagruzit(VAR / f"{vid}.json")
    c15 = variant.zagruzit(VAR / "C15.json")
    assert (c15.S1.vhod.okno, c15.S1.vhod.porog, c15.S1.vyhod.max_bar, c15.S1.trend.okno) == (50, 2.0, 5, 200)
    # сетка: окно / порог / время по таблице
    for vid, (okno, porog, vremya) in {"D01": (20, 1.5, 5), "D02": (20, 1.5, 10), "D03": (20, 2.0, 10), "D04": (50, 1.5, 5), "D05": (50, 1.5, 10),
                                       "D06": (50, 2.0, 10), "D07": (50, 2.5, 5), "D08": (50, 2.5, 10), "D09": (100, 1.5, 5), "D10": (100, 1.5, 10),
                                       "D11": (100, 2.0, 5), "D12": (100, 2.0, 10), "D13": (100, 2.5, 5), "D14": (100, 2.5, 10)}.items():
        v = zag(vid)
        assert (v.S1.vhod.okno, v.S1.vhod.porog, v.S1.vyhod.max_bar, v.S2.vhod.okno, v.S2.vhod.porog, v.S2.vyhod.max_bar) == (okno, porog, vremya, okno, porog, vremya), vid
        assert v.S1.trend.rezhim == v.S2.trend.rezhim == "po_trendu" and v.S1.trend.okno == 200 and v.S1.napravleniya == "dlinnye"
        assert v.S1 == replace(c15.S1, vhod=replace(c15.S1.vhod, okno=okno, porog=porog), vyhod=replace(c15.S1.vyhod, max_bar=vremya)), vid
        assert v.S2 == replace(c15.S2, vhod=replace(c15.S2.vhod, okno=okno, porog=porog), vyhod=replace(c15.S2.vyhod, max_bar=vremya)), vid
    # по одному изменению к C15: остальное равно C15
    for vid, izm in {"D15": dict(trend=variant.Trend(rezhim="net")),             # «без тренда» — `{"rezhim": "net"}`, прочие поля тренда — умолчания (как C11)
                     "D16": dict(rynok=replace(c15.S1.rynok, rezhim="vyshe", tf="1d", okno=200)),
                     "D17": dict(otbor=replace(c15.S1.otbor, n_sil=3)),
                     "D19": dict(vyhod=replace(c15.S1.vyhod, stop_atr=3.0)),
                     "D21": dict(dop=replace(c15.S1.dop, rezhim_vol_max=1.0)),
                     "D22": dict(napravleniya="obe"),
                     "D23": {}}.items():
        assert zag(vid).S1 == replace(c15.S1, **izm), vid
    # S2 тех же строк — то же изменение к S2 C15 (сила S2 — vyhod)
    assert zag("D15").S2 == replace(c15.S2, trend=variant.Trend(rezhim="net"))
    assert zag("D16").S2 == replace(c15.S2, rynok=replace(c15.S2.rynok, rezhim="vyshe", tf="1d", okno=200))
    assert zag("D17").S2 == replace(c15.S2, otbor=replace(c15.S2.otbor, n_sil=3, sila="vyhod"))
    assert zag("D19").S2 == replace(c15.S2, vyhod=replace(c15.S2.vyhod, stop_atr=3.0))
    assert zag("D21").S2 == replace(c15.S2, dop=replace(c15.S2.dop, rezhim_vol_max=1.0))
    assert zag("D22").S2 == replace(c15.S2, napravleniya="obe")
    assert zag("D23").S2 == c15.S2
    d15, d16, d17, d19, d21, d22 = (zag(x) for x in ("D15", "D16", "D17", "D19", "D21", "D22"))
    assert d15.S1.trend.rezhim == "net" and d15.S1.rynok.rezhim == "net"
    assert (d16.S1.rynok.rezhim, d16.S1.rynok.tf, d16.S1.rynok.okno, d16.S2.rynok.rezhim, d16.S1.trend.rezhim) == ("vyshe", "1d", 200, "vyshe", "po_trendu")
    assert (d17.S1.otbor.n_sil, d17.S1.otbor.sila, d17.S2.otbor.n_sil, d17.S2.otbor.sila) == (3, "z", 3, "vyhod")
    assert (d19.S1.vyhod.stop_atr, d19.S2.vyhod.stop_atr, d19.S1.vyhod.cel_atr, d19.S1.vyhod.atr_okno, d19.S1.vyhod.max_bar) == (3.0, 3.0, None, 14, 5)
    assert (d21.S1.dop.rezhim_vol_max, d21.S2.dop.rezhim_vol_max, d21.S1.dop.rezhim_vol_min) == (1.0, 1.0, None)
    assert (d22.S1.napravleniya, d22.S2.napravleniya, d22.S1.trend.rezhim, d22.S1.trend.okno, d22.S1.vyhod.max_bar) == ("obe", "obe", "po_trendu", 200, 5)
    # D18: окно 50, порог 1,0, 2 сильнейших, тренд 200, к средней + время 5
    d18 = zag("D18")
    assert (d18.S1.vhod.okno, d18.S1.vhod.porog, d18.S2.vhod.porog, d18.S1.otbor.n_sil, d18.S2.otbor.n_sil, d18.S1.otbor.sila, d18.S2.otbor.sila) == (50, 1.0, 1.0, 2, 2, "z", "vyhod")
    assert d18.S1 == replace(c15.S1, vhod=replace(c15.S1.vhod, porog=1.0), otbor=replace(c15.S1.otbor, n_sil=2))
    assert d18.S1.trend.okno == 200 and d18.S1.vyhod.max_bar == 5 and d18.S1.vyhod.srednyaya.tip == "z" and d18.S2.vyhod.srednyaya.tip == "peresechenie"
    # D20: выход только по времени 5 (srednyaya.tip = net, max_bar = 5)
    d20 = zag("D20")
    for p in (d20.S1, d20.S2):
        assert (p.vyhod.srednyaya.tip, p.vyhod.max_bar, p.vyhod.stop_atr, p.vyhod.cel_atr) == ("net", 5, None, None)
    assert d20.S1 == replace(c15.S1, vyhod=replace(c15.S1.vyhod, srednyaya=replace(c15.S1.vyhod.srednyaya, tip="net", z=0.5)))
    assert d20.S2 == replace(c15.S2, vyhod=replace(c15.S2.vyhod, srednyaya=replace(c15.S2.vyhod.srednyaya, tip="net")))
    # D23: дивиденды, остальное как C15
    assert zag("D23").dividendy and not c15.dividendy
    assert all(zag(v).dividendy == (v == "D23") for v in IDS)
    # D24: отбор по прошлому
    d24 = zag("D24")
    for p in (d24.S1, d24.S2):
        assert p.parametry.rezhim == "odni_na_vse" and p.parametry.kriterij == "sharpe" and p.parametry.okno_let == 5
        assert p.parametry.setka == {"vhod.okno": [20, 50, 100], "vhod.porog": [1.5, 2.0, 2.5]}
        assert len(variant.komplekty(p.parametry)) == 9
        assert p.trend.rezhim == "po_trendu" and p.trend.okno == 200 and p.vyhod.max_bar == 5 and p.vhod.baza == "otnositelno_indeksa" and p.napravleniya == "dlinnye"
    # хэши всех 24 вариантов различны и не равны хэшам C13, C15, C21 (исключённые из сетки варианты не повторены)
    hesh = {vid: variant.hesh(zag(vid)) for vid in IDS}
    assert len(set(hesh.values())) == 24
    for c in ("C13", "C15", "C21"):
        assert variant.hesh(variant.zagruzit(VAR / f"{c}.json")) not in hesh.values(), c
    assert hesh["D23"] != variant.hesh(c15)


def test_spisok_kartochki_kruga_4():
    k = json.loads((VAR / "KARTOCHKA_4.json").read_text(encoding="utf-8"))
    assert k == {"karta": 4, "varianty": IDS, "popytka_nachalo": 205}
    assert sorted(p.stem for p in VAR.glob("D[0-9][0-9].json")) == IDS
    assert "`varianty/KARTOCHKA_4.json` (`popytka_nachalo` 205)" in KARTA.read_text(encoding="utf-8")
    assert "Попытки № 205–252 (24 варианта × 2 исполнения)" in KARTA.read_text(encoding="utf-8")


def test_myutanty_kartochki_pojmany():
    rows = stroki()
    o = obshchee()
    j = zagruzit_json("D04")
    assert sverit("D04", j, rows, o) == []
    m = copy.deepcopy(j); m["S1"]["vhod"]["okno"] = 20
    assert sverit("D04", m, rows, o) == ["S1"]
    m = copy.deepcopy(j); m["S2"]["vhod"]["porog"] = 2.0
    assert sverit("D04", m, rows, o) == ["S2"]
    m = copy.deepcopy(j); m["S2"]["vyhod"]["max_bar"] = 10
    assert sverit("D04", m, rows, o) == ["S2"]
    m = copy.deepcopy(j); m["S1"]["vhod"]["baza"] = "cena"
    assert sverit("D04", m, rows, o) == ["S1"]
    m = copy.deepcopy(j); m["S1"]["napravleniya"] = "obe"
    assert sverit("D04", m, rows, o) == ["S1"]
    m = copy.deepcopy(j); m["S2"]["trend"] = {"rezhim": "net"}
    assert sverit("D04", m, rows, o) == ["S2"]
    m = copy.deepcopy(j); m["dividendy"] = True
    assert sverit("D04", m, rows, o) == ["dividendy"]
    m = copy.deepcopy(j); m["ogovorka"] = ""
    assert sverit("D04", m, rows, o) == ["ogovorka"]
    m = copy.deepcopy(j); m["semejstvo"] = "1d_korotko"
    assert sverit("D04", m, rows, o) == ["id/semejstvo"]
    m = zagruzit_json("D15"); m["S1"]["trend"] = {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False}
    assert sverit("D15", m, rows, o) == ["S1"]
    m = zagruzit_json("D16"); del m["S2"]["rynok"]
    assert sverit("D16", m, rows, o) == ["S2"]
    m = zagruzit_json("D17"); m["S1"]["otbor"]["n_sil"] = 2
    assert sverit("D17", m, rows, o) == ["S1"]
    m = zagruzit_json("D17"); m["S2"]["otbor"]["sila"] = "z"
    assert sverit("D17", m, rows, o) == ["S2"]
    m = zagruzit_json("D18"); m["S1"]["vhod"]["porog"] = 2.0
    assert sverit("D18", m, rows, o) == ["S1"]
    m = zagruzit_json("D18"); m["S2"]["otbor"]["n_sil"] = 3
    assert sverit("D18", m, rows, o) == ["S2"]
    m = zagruzit_json("D19"); m["S1"]["vyhod"]["stop_atr"] = 2.0
    assert sverit("D19", m, rows, o) == ["S1"]
    m = zagruzit_json("D20"); m["S1"]["vyhod"]["srednyaya"] = {"tip": "z", "z": 0.5}
    assert sverit("D20", m, rows, o) == ["S1"]
    m = zagruzit_json("D20"); m["S2"]["vyhod"]["max_bar"] = 10
    assert sverit("D20", m, rows, o) == ["S2"]
    m = zagruzit_json("D21"); m["S1"]["dop"] = {"rezhim_vol_min": 1.0}
    assert sverit("D21", m, rows, o) == ["S1"]
    m = zagruzit_json("D21"); m["S2"]["dop"]["rezhim_vol_max"] = 1.2
    assert sverit("D21", m, rows, o) == ["S2"]
    m = zagruzit_json("D22"); m["S2"]["napravleniya"] = "dlinnye"
    assert sverit("D22", m, rows, o) == ["S2"]
    m = zagruzit_json("D22"); m["S1"]["trend"] = {"rezhim": "net"}
    assert sverit("D22", m, rows, o) == ["S1"]
    m = zagruzit_json("D23"); m["dividendy"] = False
    assert sverit("D23", m, rows, o) == ["dividendy"]
    m = zagruzit_json("D24"); m["S1"]["parametry"]["setka"]["vhod.porog"] = [1.5, 2.0, 3.0]
    assert sverit("D24", m, rows, o) == ["S1"]
    m = zagruzit_json("D24"); m["S2"]["parametry"]["okno_let"] = 3
    assert sverit("D24", m, rows, o) == ["S2"]
    m = zagruzit_json("D24"); m["S2"]["parametry"]["rezhim"] = "svoi"
    assert sverit("D24", m, rows, o) == ["S2"]
    m = zagruzit_json("D24"); m["S1"]["parametry"] = {"rezhim": "postoyannye"}
    assert sverit("D24", m, rows, o) == ["S1"]
