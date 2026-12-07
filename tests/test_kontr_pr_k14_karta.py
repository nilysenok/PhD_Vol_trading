"""K14, G3: 34 карточки `varianty/A01.json … A34.json` читаются загрузчиком и равны строкам таблицы `KARTOCHKA_1.md` и её разделу «Общие» поле за полем.
Ожидание строится из текста таблицы отдельно от генератора JSON: строки разбираются регулярными выражениями, ссылки «A03 + …» раскрываются,
числа раздела «Общие» читаются из его текста. Мутанты: подмена числа, стороны и ТФ в карточке ловятся."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_1.md"
VAR = DOC / "varianty"
OGOV_1D = "дневной вариант: см. оговорку KARTOCHKA_1"
STORONY = {"обе": "obe", "длинные": "dlinnye"}


def chislo(s):
    return float(s.replace(",", "."))


def tablica():
    out = {}
    for ln in KARTA.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\| (A\d\d) \| (\S+) \| (\S+) / (\S+) \| (обе|длинные) \| (.*) \|$", ln)
        if m:
            out[m[1]] = dict(sem=m[2], tfs=m[3], tfv=m[4], storony=STORONY[m[5]], izm=m[6])
    return out


def obshchee():
    t = KARTA.read_text(encoding="utf-8")
    razd = t.split("## Общие для всех вариантов")[1].split("## Варианты")[0]
    g = lambda pat: re.search(pat, razd).groups()
    s1o, s1p, s1z = g(r"\*\*S1\*\*: окно средней (\d+), порог входа \|z\| > ([\d,]+), выход — \|z\| < ([\d,]+)")
    s2o, s2k = g(r"\*\*S2\*\*: окно (\d+), k = ([\d,]+)")
    tr_okno, = g(r"средней за (\d+) дней \(`trend.tf = 1d`")
    rn_okno, = g(r"своей (\d+)-дневной средней")
    adx_o, adx_p = g(r"ADX\((\d+)\) на днях < (\d+)")
    atr_o, = g(r"Стоп \d ATR\((\d+)\)")
    stop, = g(r"Стоп (\d) ATR")
    n_sil, = g(r"N = (\d+)")
    mo =re.search(r"не меньше ([\d,]+) средней за (\d+) баров и меньше ([\d,]+) средней за (\d+) баров", razd)
    ch = re.search(r"половина позиции на \+(\d+) ATR, цель (\d+) ATR, стоп (\d+) ATR", razd)
    assert "`sila = z`" in razd and "`sila = vyhod`" in razd and "пауза 0" in razd and "основная" in razd
    return dict(s1_okno=int(s1o), s1_porog=chislo(s1p), s1_z=chislo(s1z), s2_okno=int(s2o), s2_k=chislo(s2k), trend_okno=int(tr_okno),
                rynok_okno=int(rn_okno), adx_okno=int(adx_o), adx_porog=float(adx_p), atr_okno=int(atr_o), stop=float(stop), n_sil=int(n_sil),
                min_doli=chislo(mo[1]), min_okno=int(mo[2]), max_doli=chislo(mo[3]), max_okno=int(mo[4]),
                ch_doliya=0.5 if "половина" in razd else None, ch_uroven=float(ch[1]), ch_cel=float(ch[2]), ch_stop=float(ch[3]))


def priznaki(izm, tab, tfv):
    """Множество признаков из текста столбца «изменения к общему» с раскрытием ссылки на строку-основу."""
    f = set()
    m = re.match(r"^(A\d\d)\b", izm)
    if m:
        f |= priznaki(tab[m[1]]["izm"], tab, tab[m[1]]["tfv"])
    ch = re.search(r"частичный выход ([\d,]+) на (\d+) ATR, цель (\d+) ATR, стоп (\d+) ATR", izm)
    if ch:
        f.add(("chast", chislo(ch[1]), float(ch[2]), float(ch[3]), float(ch[4])))
        izm = izm.replace(ch[0], "")
    for m in re.finditer(r"тренд `po_trendu` (\w+) (\d+)", izm):
        f.add(("trend", m[1], int(m[2])))
    for m in re.finditer(r"тренд `bez_trenda`(?: на (\w+),)? ADX(\d+) < (\d+)", izm):
        f.add(("bez", m[1] or tfv, int(m[2]), float(m[3])))
    for m in re.finditer(r"рынок `vyshe` (\w+) (\d+)", izm):
        f.add(("rynok", m[1], int(m[2])))
    if "подтверждение разворотом" in izm:
        f.add(("razvorot",))
    for m in re.finditer(r"выход по времени (\d+) бар", izm):
        f.add(("vremya", int(m[1])))
    for m in re.finditer(r"стоп (\d+) ATR", izm):
        f.add(("stop", float(m[1])))
    for m in re.finditer(r"(\d+) сильнейших", izm):
        f.add(("n_sil", int(m[1])))
    for m in re.finditer(r"окно (\d+) вместо (\d+)", izm):
        f.add(("okno", int(m[1])))
    for m in re.finditer(r"фильтр объёма: min \((\d+); ([\d,]+)\), max \((\d+); ([\d,]+)\)", izm):
        f.add(("obem", int(m[1]), chislo(m[2]), int(m[3]), chislo(m[4])))
    return f


def ozhidaemoe(sid, r, f, o):
    d = {"tf_signala": r["tfs"], "tf_vhoda": r["tfv"], "sessii": "osnovnaya", "napravleniya": r["storony"],
         "vhod": {"okno": o["s1_okno"] if sid == "S1" else o["s2_okno"], "porog": o["s1_porog"] if sid == "S1" else o["s2_k"],
                  "razvorot": ("razvorot",) in f}}
    y = {"srednyaya": {"tip": "z", "z": o["s1_z"]} if sid == "S1" else {"tip": "peresechenie"}, "atr_okno": o["atr_okno"], "pauza": 0}
    for x in f:
        if x[0] == "okno":
            d["vhod"]["okno"] = x[1]
        elif x[0] == "trend":
            d["trend"] = {"rezhim": "po_trendu", "tf": x[1], "okno": x[2], "naklon": False}
            assert x[2] == o["trend_okno"]
        elif x[0] == "bez":
            d["trend"] = {"rezhim": "bez_trenda", "tf": x[1], "adx_okno": x[2], "adx_porog": x[3]}
            assert (x[2], x[3]) == (o["adx_okno"], o["adx_porog"])
        elif x[0] == "rynok":
            d["rynok"] = {"rezhim": "vyshe", "tf": x[1], "okno": x[2]}
            assert x[2] == o["rynok_okno"]
        elif x[0] == "vremya":
            y["max_bar"] = x[1]
        elif x[0] == "stop":
            y["stop_atr"] = x[1]
            assert x[1] == o["stop"]
        elif x[0] == "chast":
            assert (x[1], x[2], x[3], x[4]) == (o["ch_doliya"], o["ch_uroven"], o["ch_cel"], o["ch_stop"])
            y["stop_atr"], y["cel_atr"], y["chastichnyj"] = x[4], x[3], {"doliya": x[1], "uroven_atr": x[2]}
        elif x[0] == "n_sil":
            assert x[1] == o["n_sil"]
            d["otbor"] = {"n_sil": x[1], "sila": "z" if sid == "S1" else "vyhod"}
        elif x[0] == "obem":
            assert (x[1], x[2], x[3], x[4]) == (o["min_okno"], o["min_doli"], o["max_okno"], o["max_doli"])
            d["obem"] = {"min_obem": {"okno": x[1], "doli": x[2]}, "max_obem": {"okno": x[3], "doli": x[4]}}
    d["vyhod"] = y
    d["parametry"] = {"rezhim": "postoyannye"}
    return d


def zagruzit_json(vid):
    return json.loads((VAR / f"{vid}.json").read_text(encoding="utf-8"))


def sverit(vid, j, tab, o):
    """Список расхождений карточки j с ожиданием по строке таблицы (пусто — равны)."""
    r = tab[vid]
    f = priznaki(r["izm"], tab, r["tfv"])
    bad = []
    if j.get("id") != vid or j.get("semejstvo") != r["sem"]:
        bad.append("id/semejstvo")
    if j.get("ogovorka") != (OGOV_1D if int(vid[1:]) <= 12 else ""):
        bad.append("ogovorka")
    if r["izm"] not in j.get("opisanie", "") or r["tfs"] not in j["opisanie"]:
        bad.append("opisanie")
    for sid in ("S1", "S2"):
        if j.get(sid) != ozhidaemoe(sid, r, f, o):
            bad.append(sid)
    if set(j) != {"id", "opisanie", "semejstvo", "ogovorka", "S1", "S2"}:
        bad.append("klyuchi")
    return bad


def test_tablica_34_stroki_i_obshchee_chitaetsya():
    tab = tablica()
    assert list(tab) == [f"A{i:02d}" for i in range(1, 35)]
    o = obshchee()
    assert (o["s1_okno"], o["s1_porog"], o["s1_z"], o["s2_okno"], o["s2_k"]) == (20, 2.0, 0.5, 20, 2.0)
    assert (o["trend_okno"], o["rynok_okno"], o["adx_okno"], o["adx_porog"], o["atr_okno"], o["stop"], o["n_sil"]) == (200, 200, 14, 25.0, 14, 3.0, 3)
    assert (o["min_okno"], o["min_doli"], o["max_okno"], o["max_doli"]) == (20, 0.5, 5, 1.0)


@pytest.mark.parametrize("vid", [f"A{i:02d}" for i in range(1, 35)])
def test_kartochka_ravna_stroke_tablicy_i_gruzitsya(vid):
    tab, o = tablica(), obshchee()
    j = zagruzit_json(vid)
    assert sverit(vid, j, tab, o) == [], vid
    v = variant.zagruzit(VAR / f"{vid}.json")                     # загрузчик принимает: допустимые значения, нет лишних ключей
    r = tab[vid]
    assert v.id == vid and v.semejstvo == r["sem"]
    for sid in ("S1", "S2"):
        p = getattr(v, sid)
        assert (p.tf_signala, p.tf_vhoda, p.napravleniya, p.sessii, p.parametry.rezhim) == (r["tfs"], r["tfv"], r["storony"], "osnovnaya", "postoyannye")


def test_spisok_kartochki_kruga_1():
    k = json.loads((VAR / "KARTOCHKA_1.json").read_text(encoding="utf-8"))
    assert k == {"karta": 1, "varianty": [f"A{i:02d}" for i in range(1, 35)], "popytka_nachalo": 1}
    assert sorted(p.stem for p in VAR.glob("A[0-9][0-9].json")) == k["varianty"]


def test_myutanty_kartochki_pojmany():
    tab, o = tablica(), obshchee()
    j = zagruzit_json("A17")
    assert sverit("A17", j, tab, o) == []
    m = copy.deepcopy(j); m["S1"]["vyhod"]["max_bar"] = 13
    assert sverit("A17", m, tab, o) == ["S1"]
    m = copy.deepcopy(j); m["S2"]["napravleniya"] = "obe"
    assert sverit("A17", m, tab, o) == ["S2"]
    m = copy.deepcopy(j); m["S1"]["tf_vhoda"] = "1h"
    assert sverit("A17", m, tab, o) == ["S1"]
    m = copy.deepcopy(j); m["S2"]["trend"]["okno"] = 100
    assert sverit("A17", m, tab, o) == ["S2"]
    m = copy.deepcopy(j); del m["S1"]["vyhod"]["stop_atr"]
    assert sverit("A17", m, tab, o) == ["S1"]
    m = copy.deepcopy(j); m["ogovorka"] = OGOV_1D
    assert sverit("A17", m, tab, o) == ["ogovorka"]
    m = zagruzit_json("A12"); m["S1"]["vyhod"]["chastichnyj"]["uroven_atr"] = 2.0
    assert sverit("A12", m, tab, o) == ["S1"]
    m = zagruzit_json("A11"); m["S2"]["obem"]["max_obem"]["okno"] = 10
    assert sverit("A11", m, tab, o) == ["S2"]
