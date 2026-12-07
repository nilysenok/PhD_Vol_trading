"""K17, круг 5, G4: 14 карточек `varianty/E01.json … E14.json` читаются загрузчиком и равны исходным вариантам из столбца «исходный» `KARTOCHKA_5.md` во всех
полях правил; отличаются только `den` (= osnovnaya), `id`, `opisanie`, `semejstvo`, `ogovorka`. Ожидание строится из текста карточки (таблица «Варианты»,
строка про семейства, число попыток) отдельно от генератора JSON. Мутанты: подмена окна, порога, выхода, базы, `den`, исходного варианта, лишний ключ — ловятся."""
import copy
import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_5.md"
VAR = DOC / "varianty"
IDS = [f"E{i:02d}" for i in range(1, 15)]
SVOBODNYE = ("den", "id", "opisanie", "semejstvo", "ogovorka")       # поля, которыми E-вариант вправе отличаться от исходного
OGOV = "дневной вариант: см. оговорку KARTOCHKA_5"


def tablica():
    """{E-id: (исходный id, текст столбца «правила исходного»)} из таблицы карточки."""
    r = {}
    for ln in KARTA.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\| (E\d\d) \| (\w+) \| (.*) \|$", ln)
        if m:
            r[m[1]] = (m[2], m[3])
    return r


def semejstva():
    """{E-id: семейство} из строки «Семейство E01–E13: `…`; E14: `…`»."""
    m = re.search(r"Семейство (E\d\d)–(E\d\d): `(\w+)`; (E\d\d): `(\w+)`", KARTA.read_text(encoding="utf-8"))
    a, b = int(m[1][1:]), int(m[2][1:])
    r = {f"E{i:02d}": m[3] for i in range(a, b + 1)}
    r[m[4]] = m[5]
    return r


def zag(vid):
    return json.loads((VAR / f"{vid}.json").read_text(encoding="utf-8"))


def sverit(eid, j, rows, sem):
    """Список расхождений карточки j (dict) с ожиданием: исходный вариант + den. Пусто — равна."""
    src, pravila = rows[eid]
    s = zag(src)
    bad = []
    if j.get("id") != eid:
        bad.append("id")
    if j.get("semejstvo") != sem[eid]:
        bad.append("semejstvo")
    if j.get("ogovorka") != OGOV:
        bad.append("ogovorka")
    op = j.get("opisanie", "")
    if eid not in op or "`den = osnovnaya`" not in op or f"исходный вариант {src}: " not in op or pravila not in op:
        bad.append("opisanie")
    if j.get("den") != "osnovnaya":
        bad.append("den")
    if "den" in s:
        bad.append("istochnik_s_den")
    ochen = {k: v for k, v in j.items() if k not in SVOBODNYE}
    istok = {k: v for k, v in s.items() if k not in SVOBODNYE}
    for k in sorted(set(ochen) | set(istok)):
        if ochen.get(k, "<нет>") != istok.get(k, "<нет>"):
            bad.append(k)
    return bad


def test_tablica_14_strok_i_semejstva():
    rows, sem = tablica(), semejstva()
    assert list(rows) == IDS and list(sem) == IDS
    assert [rows[e][0] for e in IDS] == ["D07", "D06", "C15", "D08", "D21", "D22", "C13", "D03", "D11", "D12", "D17", "D15", "D20", "B29"]
    assert {sem[e] for e in IDS[:13]} == {"1d_otn_sinhr"} and sem["E14"] == "1d_korotko_sinhr"
    t = KARTA.read_text(encoding="utf-8")
    assert "Попытки № 253–280 (14 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 253" in t


@pytest.mark.parametrize("eid", IDS)
def test_e_ravna_ishodnomu_plyus_den_i_gruzitsya(eid):
    rows, sem = tablica(), semejstva()
    j = zag(eid)
    assert sverit(eid, j, rows, sem) == [], eid
    src = rows[eid][0]
    v, v0 = variant.zagruzit(VAR / f"{eid}.json"), variant.zagruzit(VAR / f"{src}.json")
    assert v.den == "osnovnaya" and v0.den == "fajl"
    assert v.id == eid and v.semejstvo == sem[eid]
    assert (v.S1, v.S2, v.dividendy) == (v0.S1, v0.S2, v0.dividendy)                # правила — в точности исходного
    assert variant.hesh(v) == variant.hesh(replace(v0, den="osnovnaya", id=eid, semejstvo=sem[eid], opisanie=v.opisanie, ogovorka=OGOV))
    assert variant.hesh(v) != variant.hesh(v0)                                      # den входит в хэш: исходный и E не путаются
    assert set(j) == ({"id", "opisanie", "semejstvo", "ogovorka", "den", "S1", "S2"} | ({"dividendy"} if "dividendy" in zag(src) else set()))


def test_osobye_stroki_po_tekstu_karty():
    """Точечно: что именно у исходных вариантов (по карточке 4 и 5), чтобы сверка не была тавтологией."""
    z = lambda e: variant.zagruzit(VAR / f"{e}.json")
    assert (z("E01").S1.vhod.okno, z("E01").S1.vhod.porog, z("E01").S1.vyhod.max_bar, z("E01").S1.vhod.baza) == (50, 2.5, 5, "otnositelno_indeksa")
    assert (z("E02").S1.vhod.okno, z("E02").S1.vhod.porog, z("E02").S1.vyhod.max_bar) == (50, 2.0, 10)
    assert (z("E03").S2.vhod.okno, z("E03").S2.vhod.porog, z("E03").S2.vyhod.max_bar) == (50, 2.0, 5)
    assert z("E05").S1.dop.rezhim_vol_max == 1.0 and z("E05").S2.dop.rezhim_vol_max == 1.0
    assert z("E06").S1.napravleniya == z("E06").S2.napravleniya == "obe"
    assert z("E11").S1.otbor.n_sil == 3 and z("E11").S2.otbor.sila == "vyhod"
    assert z("E12").S1.trend.rezhim == "net"
    assert z("E13").S1.vyhod.srednyaya.tip == "net" and z("E13").S1.vyhod.max_bar == 5
    assert (z("E14").S1.vhod.baza, z("E14").S1.vhod.okno, z("E14").S1.vhod.porog, z("E14").S1.vyhod.max_bar) == ("cena", 20, 2.0, 5)
    assert all(z(e).S1.tf_signala == z(e).S1.tf_vhoda == "1d" for e in IDS)
    assert all(not z(e).dividendy for e in IDS)
    assert len({variant.hesh(z(e)) for e in IDS}) == 14


def test_spisok_kartochki_kruga_5():
    k = json.loads((VAR / "KARTOCHKA_5.json").read_text(encoding="utf-8"))
    assert k == {"karta": 5, "varianty": IDS, "popytka_nachalo": 253}
    assert sorted(p.stem for p in VAR.glob("E[0-9][0-9].json")) == IDS


def test_myutanty_kartochek_pojmany():
    rows, sem = tablica(), semejstva()
    j = zag("E02")
    assert sverit("E02", j, rows, sem) == []
    m = copy.deepcopy(j); m["S1"]["vhod"]["okno"] = 20
    assert sverit("E02", m, rows, sem) == ["S1"]
    m = copy.deepcopy(j); m["S2"]["vhod"]["porog"] = 2.5
    assert sverit("E02", m, rows, sem) == ["S2"]
    m = copy.deepcopy(j); m["S2"]["vyhod"]["max_bar"] = 5
    assert sverit("E02", m, rows, sem) == ["S2"]
    m = copy.deepcopy(j); m["S1"]["vhod"]["baza"] = "cena"
    assert sverit("E02", m, rows, sem) == ["S1"]
    m = copy.deepcopy(j); m["den"] = "fajl"
    assert sverit("E02", m, rows, sem) == ["den"]
    m = copy.deepcopy(j); del m["den"]
    assert sverit("E02", m, rows, sem) == ["den"]
    m = copy.deepcopy(j); m["dividendy"] = True
    assert sverit("E02", m, rows, sem) == ["dividendy"]
    m = copy.deepcopy(j); m["lishnee"] = 1
    assert sverit("E02", m, rows, sem) == ["lishnee"]
    m = copy.deepcopy(j); m["semejstvo"] = "1d_otn"
    assert sverit("E02", m, rows, sem) == ["semejstvo"]
    m = copy.deepcopy(j); m["id"] = "E03"
    assert sverit("E02", m, rows, sem) == ["id"]
    assert sverit("E02", zag("E03"), rows, sem) != []                                # карточка другого варианта
    m = zag("E06"); m["S2"]["napravleniya"] = "dlinnye"
    assert sverit("E06", m, rows, sem) == ["S2"]
    m = zag("E14"); m["S1"]["vhod"]["baza"] = "otnositelno_indeksa"
    assert sverit("E14", m, rows, sem) == ["S1"]
    m = zag("E13"); m["S1"]["vyhod"]["srednyaya"] = {"tip": "z", "z": 0.5}
    assert sverit("E13", m, rows, sem) == ["S1"]
