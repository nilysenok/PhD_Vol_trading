"""K15, круг 2, G1: 42 карточки `varianty/B01.json … B42.json` читаются загрузчиком и равны строкам таблиц `KARTOCHKA_2.md` и её разделу «Общие» поле за полем.
Ожидание строится из текста таблиц отдельно от генератора JSON: строки разбираются регулярными выражениями, ссылки «B25 с порогом 2,5», «B30 + время 6»,
«B39, но `svoi`», «B40 + `pribylnost`» раскрываются, числа раздела «Общие» читаются из его текста. Мутанты: подмена числа, стороны, ТФ, сетки, доли в карточке ловятся."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_2.md"
VAR = DOC / "varianty"
OGOV_1D = "дневной вариант: см. оговорку KARTOCHKA_2"
IDS = [f"B{i:02d}" for i in range(1, 43)]


def chislo(s):
    return float(s.replace(",", "."))


def tablicy():
    """(таблица 1: B01–B24 {okno, porog, trend, vremya}, таблица 2: B25–B42 {sem, tfs, tfv, izm})."""
    p1, p2 = {}, {}
    for ln in KARTA.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\| (B\d\d) \| (\d+) \| ([\d,]+) \| (да|нет) \| (к средней(?: \+ время (\d+))?) \|$", ln)
        if m:
            p1[m[1]] = dict(okno=int(m[2]), porog=chislo(m[3]), trend=m[4] == "да", vremya=int(m[6]) if m[6] else None, izm=ln)
            continue
        m = re.match(r"^\| (B\d\d) \| (\S+) \| (\S+) / (\S+) \| (.*) \|$", ln)
        if m:
            p2[m[1]] = dict(sem=m[2], tfs=m[3], tfv=m[4], izm=m[5])
    return p1, p2


def obshchee():
    t = KARTA.read_text(encoding="utf-8")
    razd = t.split("## Общие для всех вариантов")[1].split("## Варианты")[0]
    g = lambda pat: re.search(pat, razd).groups()
    z, = g(r"S1 — выход \|z\| < (\d+(?:,\d+)?)")
    tr_okno, = g(r"`po_trendu` 1d (\d+)")
    rn_okno, = g(r"`vyshe` 1d (\d+)")
    atr, = g(r"`atr_okno` (\d+)")
    assert "S2 — пересечение средней" in razd and "сила для отбора — S1 `z`, S2 `vyhod`" in razd and "`vyhod.max_bar = n`" in razd
    assert "сессии — основная" in razd and "только длинные" in razd and "параметры постоянные" in razd
    return dict(s1_z=chislo(z), trend_okno=int(tr_okno), rynok_okno=int(rn_okno), atr_okno=int(atr))


def semejstva():
    t = KARTA.read_text(encoding="utf-8")
    m = re.search(r"Семейство B01–B24: `(\w+)`", t)
    assert m
    return m[1]


def osnova():
    return dict(okno=20, porog=None, trend=True, rynok=False, vremya=None, obem=None, doliya=None, n_sil=None, obe=False, par=None, prib=None)


def priznaki(vid, p1, p2):
    """Признаки варианта по тексту таблиц, ссылки на другие строки раскрываются."""
    if vid in p1:
        r = p1[vid]
        f = osnova()
        f.update(okno=r["okno"], porog=r["porog"], trend=r["trend"], vremya=r["vremya"])
        return f
    izm = p2[vid]["izm"]
    m = re.match(r"^(B\d\d)\b(.*)$", izm)
    if m:                               # «B25 с порогом 2,5», «B30 + время 6», «B39, но `svoi`», «B40 + `pribylnost {3; 0.0}`»
        f = priznaki(m[1], p1, p2)
        rest = m[2]
        for x in re.finditer(r"с порогом (\d+(?:,\d+)?)", rest):
            f["porog"] = chislo(x[1])
        for x in re.finditer(r"\+ время (\d+)", rest):
            f["vremya"] = int(x[1])
        for x in re.finditer(r"но `(svoi|odni_na_vse)`", rest):
            f["par"] = dict(f["par"], rezhim=x[1])
        for x in re.finditer(r"`pribylnost \{(\d+); ([\d.]+)\}`", rest):
            f["prib"] = (int(x[1]), float(x[2]))
        assert re.sub(r"с порогом \d+(?:,\d+)?|\+ время \d+|, но `\w+`(?: \(свои у каждой бумаги\))?|\+ `pribylnost \{[\d; .]+\}`", "", rest).strip(" ,") == "", (vid, rest)
        return f
    f = osnova()
    if m := re.search(r"окно (\d+), порог (\d+(?:,\d+)?)", izm):
        f["okno"], f["porog"] = int(m[1]), chislo(m[2])
    f["trend"] = "тренд 200" in izm or "тренд `po_trendu` 200" in izm
    if "рынок `vyshe` 1d 200" in izm:
        f["rynok"] = True
    if m := re.search(r"объём бара не меньше (\d+(?:,\d+)?) средней за (\d+) баров \(`min_obem \{(\d+); ([\d.]+)\}`\)", izm):
        assert (int(m[2]), chislo(m[1])) == (int(m[3]), float(m[4]))
        f["obem"] = (int(m[3]), float(m[4]))
    if m := re.search(r"время (\d+)", izm):
        f["vremya"] = int(m[1])
    if m := re.search(r"`srednyaya.tip = doliya`, `doliya = ([\d.]+)`", izm):
        f["doliya"] = float(m[1])
    if m := re.search(r"`n_sil = (\d+)`", izm):
        f["n_sil"] = int(m[1])
    if "обе стороны" in izm:
        f["obe"] = True
    if m := re.search(r"параметры `(odni_na_vse)`: сетка окно \{([\d, ]+)\} × порог \{([\d,; ]+)\}, критерий `(sharpe)`, окно (\d+) лет", izm):
        okna = [int(x) for x in m[2].split(",")]
        porogi = [chislo(x) for x in m[3].split(";")]
        f["par"] = dict(rezhim=m[1], setka={"vhod.okno": okna, "vhod.porog": porogi}, kriterij=m[4], okno_let=int(m[5]))
        f["porog"] = porogi[0]      # значение до подстановки сетки = первая комбинация (KRUG_2_opredeleniya, Р25)
        f["okno"] = okna[0]
    if m := re.search(r"`pribylnost \{(\d+); ([\d.]+)\}`", izm):
        f["prib"] = (int(m[1]), float(m[2]))
    if f["porog"] is None:
        raise AssertionError(f"{vid}: порог не найден в строке")
    return f


def ozhidaemoe(sid, tfs, tfv, f, o):
    d = {"tf_signala": tfs, "tf_vhoda": tfv, "sessii": "osnovnaya", "napravleniya": "obe" if f["obe"] else "dlinnye",
         "vhod": {"okno": f["okno"], "porog": f["porog"], "razvorot": False}}
    if f["trend"]:
        d["trend"] = {"rezhim": "po_trendu", "tf": "1d", "okno": o["trend_okno"], "naklon": False}
    if f["obem"]:
        d["obem"] = {"min_obem": {"okno": f["obem"][0], "doli": f["obem"][1]}}
    if f["rynok"]:
        d["rynok"] = {"rezhim": "vyshe", "tf": "1d", "okno": o["rynok_okno"]}
    if f["doliya"]:
        sr = {"tip": "doliya", "doliya": f["doliya"]}
    else:
        sr = {"tip": "z", "z": o["s1_z"]} if sid == "S1" else {"tip": "peresechenie"}
    y = {"srednyaya": sr, "atr_okno": o["atr_okno"], "pauza": 0}
    if f["vremya"]:
        y["max_bar"] = f["vremya"]
    d["vyhod"] = y
    ot = {}
    if f["n_sil"]:
        ot.update(n_sil=f["n_sil"], sila="z" if sid == "S1" else "vyhod")
    if f["prib"]:
        ot["pribylnost"] = {"okno_let": f["prib"][0], "min_summa": f["prib"][1]}
    if ot:
        d["otbor"] = ot
    if f["par"]:
        d["parametry"] = {"rezhim": f["par"]["rezhim"], "setka": f["par"]["setka"], "kriterij": f["par"]["kriterij"], "okno_let": f["par"]["okno_let"]}
    else:
        d["parametry"] = {"rezhim": "postoyannye"}
    return d


def zagruzit_json(vid):
    return json.loads((VAR / f"{vid}.json").read_text(encoding="utf-8"))


def sverit(vid, j, p1, p2, o):
    """Список расхождений карточки j с ожиданием по строке таблицы (пусто — равны)."""
    f = priznaki(vid, p1, p2)
    if vid in p1:
        tfs = tfv = "1d"
        sem = semejstva()
    else:
        tfs, tfv, sem = p2[vid]["tfs"], p2[vid]["tfv"], p2[vid]["sem"]
    bad = []
    if j.get("id") != vid or j.get("semejstvo") != sem:
        bad.append("id/semejstvo")
    if j.get("ogovorka") != ("" if vid in {f"B{i}" for i in range(30, 36)} else OGOV_1D):
        bad.append("ogovorka")
    tekst = p2[vid]["izm"] if vid in p2 else ""
    if f"ТФ сигнала {tfs}" not in j.get("opisanie", "") or f"ТФ входа {tfv}" not in j["opisanie"] or (tekst and tekst not in j["opisanie"]):
        bad.append("opisanie")
    if vid in p1 and not all(s in j.get("opisanie", "") for s in (f"окно {p1[vid]['okno']}", f"тренд 200 {'да' if p1[vid]['trend'] else 'нет'}")):
        bad.append("opisanie")
    for sid in ("S1", "S2"):
        if j.get(sid) != ozhidaemoe(sid, tfs, tfv, f, o):
            bad.append(sid)
    if set(j) != {"id", "opisanie", "semejstvo", "ogovorka", "S1", "S2"}:
        bad.append("klyuchi")
    return bad


def test_tablicy_42_stroki_i_obshchee_chitaetsya():
    p1, p2 = tablicy()
    assert list(p1) == IDS[:24] and list(p2) == IDS[24:]
    o = obshchee()
    assert (o["s1_z"], o["trend_okno"], o["rynok_okno"], o["atr_okno"]) == (0.5, 200, 200, 14)
    assert semejstva() == "1d_gluboko"
    # решётка B01–B24: окно {20, 50} × порог {2,5; 3,0; 3,5} × тренд {нет, да} × выход {к средней, + время 5}
    assert [(r["okno"], r["porog"], r["trend"], r["vremya"]) for r in p1.values()] == \
        [(w, p, t, v) for w in (20, 50) for p in (2.5, 3.0, 3.5) for t in (False, True) for v in (None, 5)]


@pytest.mark.parametrize("vid", IDS)
def test_kartochka_ravna_stroke_tablicy_i_gruzitsya(vid):
    p1, p2 = tablicy()
    o = obshchee()
    j = zagruzit_json(vid)
    assert sverit(vid, j, p1, p2, o) == [], vid
    v = variant.zagruzit(VAR / f"{vid}.json")                   # загрузчик принимает: допустимые значения, нет лишних ключей
    assert v.id == vid
    f = priznaki(vid, p1, p2)
    for sid in ("S1", "S2"):
        p = getattr(v, sid)
        assert p.tf_signala == p.tf_vhoda
        assert (p.vhod.okno, p.vhod.porog) == (f["okno"], f["porog"])
        assert (p.parametry.rezhim != "postoyannye") == bool(f["par"])


def test_osobye_stroki():
    """Точечные проверки B27, B31, B37, B38, B39–B42 против таблицы (не только через общий разбор)."""
    v = variant.zagruzit(VAR / "B27.json")
    assert (v.S1.vyhod.srednyaya.tip, v.S1.vyhod.srednyaya.doliya, v.S2.vyhod.srednyaya.tip, v.S2.vyhod.srednyaya.doliya) == ("doliya", 0.5, "doliya", 0.5)
    v = variant.zagruzit(VAR / "B31.json")
    assert (v.S1.tf_vhoda, v.S1.vhod.porog, v.S1.vyhod.max_bar, v.S2.vyhod.max_bar) == ("4h", 3.0, 6, 6)
    v = variant.zagruzit(VAR / "B33.json")
    assert (v.S1.tf_vhoda, v.S1.vyhod.max_bar) == ("1h", 9)
    v = variant.zagruzit(VAR / "B37.json")
    assert (v.S1.napravleniya, v.S2.napravleniya, v.S1.trend.rezhim) == ("obe", "obe", "po_trendu")
    v = variant.zagruzit(VAR / "B38.json")
    assert (v.S1.otbor.n_sil, v.S1.otbor.sila, v.S2.otbor.n_sil, v.S2.otbor.sila) == (1, "z", 1, "vyhod")
    v = variant.zagruzit(VAR / "B36.json")
    assert (v.S1.rynok.rezhim, v.S1.rynok.tf, v.S1.rynok.okno, v.S1.trend.okno) == ("vyshe", "1d", 200, 200)
    for vid, rezhim, prib in (("B39", "odni_na_vse", None), ("B40", "svoi", None), ("B41", "postoyannye", 3), ("B42", "svoi", 3)):
        v = variant.zagruzit(VAR / f"{vid}.json")
        for p in (v.S1, v.S2):
            assert p.parametry.rezhim == rezhim
            assert (p.otbor.pribylnost.okno_let if p.otbor.pribylnost else None) == prib
            if rezhim != "postoyannye":
                assert p.parametry.setka == {"vhod.okno": [20, 50], "vhod.porog": [2.0, 2.5, 3.0, 3.5]}
                assert (p.parametry.kriterij, p.parametry.okno_let) == ("sharpe", 5)
                assert len(variant.komplekty(p.parametry)) == 8
    v = variant.zagruzit(VAR / "B25.json")
    assert (v.S1.obem.min_obem.okno, v.S1.obem.min_obem.doli, v.S1.obem.max_obem) == (20, 2.0, None)


def test_spisok_kartochki_kruga_2():
    k = json.loads((VAR / "KARTOCHKA_2.json").read_text(encoding="utf-8"))
    assert k == {"karta": 2, "varianty": IDS, "popytka_nachalo": 69}
    assert sorted(p.stem for p in VAR.glob("B[0-9][0-9].json")) == IDS


def test_myutanty_kartochki_pojmany():
    p1, p2 = tablicy()
    o = obshchee()
    # B28: окно 20, порог 2,0, тренд 200, время 3
    j = zagruzit_json("B28")
    assert sverit("B28", j, p1, p2, o) == []
    m = copy.deepcopy(j); m["S1"]["vyhod"]["max_bar"] = 4
    assert sverit("B28", m, p1, p2, o) == ["S1"]
    m = copy.deepcopy(j); m["S2"]["napravleniya"] = "obe"
    assert sverit("B28", m, p1, p2, o) == ["S2"]
    m = copy.deepcopy(j); m["S1"]["tf_vhoda"] = "1h"
    assert sverit("B28", m, p1, p2, o) == ["S1"]
    m = copy.deepcopy(j); m["S2"]["trend"]["okno"] = 100
    assert sverit("B28", m, p1, p2, o) == ["S2"]
    m = copy.deepcopy(j); del m["S1"]["trend"]
    assert sverit("B28", m, p1, p2, o) == ["S1"]
    m = copy.deepcopy(j); m["ogovorka"] = ""
    assert sverit("B28", m, p1, p2, o) == ["ogovorka"]
    # решётка B01–B24
    m = zagruzit_json("B14"); m["S2"]["vhod"]["porog"] = 3.0
    assert sverit("B14", m, p1, p2, o) == ["S2"]
    m = zagruzit_json("B13"); m["S1"]["vyhod"]["max_bar"] = 5
    assert sverit("B13", m, p1, p2, o) == ["S1"]
    m = zagruzit_json("B24"); m["S1"]["vhod"]["okno"] = 20
    assert sverit("B24", m, p1, p2, o) == ["S1"]
    # объём, доля пути, одна бумага, сетка, прибыльность, рынок
    m = zagruzit_json("B26"); m["S1"]["obem"]["min_obem"]["doli"] = 1.5
    assert sverit("B26", m, p1, p2, o) == ["S1"]
    m = zagruzit_json("B27"); m["S2"]["vyhod"]["srednyaya"]["doliya"] = 0.6
    assert sverit("B27", m, p1, p2, o) == ["S2"]
    m = zagruzit_json("B38"); m["S2"]["otbor"]["n_sil"] = 2
    assert sverit("B38", m, p1, p2, o) == ["S2"]
    m = zagruzit_json("B39"); m["S1"]["parametry"]["setka"]["vhod.porog"] = [2.0, 2.5, 3.0]
    assert sverit("B39", m, p1, p2, o) == ["S1"]
    m = zagruzit_json("B40"); m["S2"]["parametry"]["rezhim"] = "odni_na_vse"
    assert sverit("B40", m, p1, p2, o) == ["S2"]
    m = zagruzit_json("B41"); m["S1"]["otbor"]["pribylnost"]["okno_let"] = 2
    assert sverit("B41", m, p1, p2, o) == ["S1"]
    m = zagruzit_json("B42"); del m["S2"]["otbor"]
    assert sverit("B42", m, p1, p2, o) == ["S2"]
    m = zagruzit_json("B36"); del m["S1"]["rynok"]
    assert sverit("B36", m, p1, p2, o) == ["S1"]
    m = zagruzit_json("B35"); m["S1"]["tf_signala"] = "4h"; m["S1"]["tf_vhoda"] = "4h"
    assert sverit("B35", m, p1, p2, o) == ["S1"]
