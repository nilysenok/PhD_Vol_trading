"""K18, круг 6, G4: 8 карточек `varianty/F01.json … F08.json` и `KARTOCHKA_6.json` читаются загрузчиком и равны таблице «Варианты» и строке «Общие для всех вариантов»
`KARTOCHKA_6.md` поле за полем. Ожидание строится из текста карточки (разбор столбца «члены ансамбля», строки про общие поля, число попыток) отдельно от генератора JSON.
Толкование (`KRUG_6_opredeleniya.md`): параметр, у которого в таблице одно значение, — постоянное поле правил, а не ось ансамбля; у остальных осей значения — список поля
`ansambl` у S1 и S2, базовое значение поля правил — первое значение списка. Мутанты сверки: подмена окна, порога, времени, сторон, тренда, базы, дивидендов, `den`, оси."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_6.md"
VAR = DOC / "varianty"
IDS = [f"F{i:02d}" for i in range(1, 9)]
OGOV = "дневной вариант: см. оговорку KARTOCHKA_6"
CHLENOV = {"F01": 9, "F02": 9, "F03": 18, "F04": 6, "F05": 18, "F06": 18, "F07": 18, "F08": 18}
SEMEJSTVA = {"F01": "1d_otn_ans", "F02": "1d_otn_ans", "F03": "1d_otn_ans", "F04": "1d_otn_ans", "F05": "1d_otn_ans_obe", "F06": "1d_otn_ans",
             "F07": "1d_div", "F08": "1d_cena_ans"}


def tekst():
    return KARTA.read_text(encoding="utf-8")


def tablica():
    """{F-id: (семейство, текст столбца «члены ансамбля»)} из таблицы карточки."""
    r = {}
    for ln in tekst().splitlines():
        m = re.match(r"^\| (F\d\d) \| (\w+) \| (.*) \|$", ln)
        if m:
            r[m[1]] = (m[2], m[3])
    return r


def razbor_setki(kol):
    """(окна, пороги, времена, N) из текста вида «окно {20, 50, 100} × порог {1,5; 2,0; 2,5}, время 5 — 9 членов»; значения с запятой-десятичной — через `;`."""
    okna = [int(x) for x in re.search(r"окно \{([\d, ]+)\}", kol)[1].split(",")]
    m = re.search(r"порог \{([\d,; ]+)\}", kol)
    porogi = [float(x.replace(",", ".")) for x in m[1].split(";")] if m else [float(re.search(r"порог (\d+,\d+)", kol)[1].replace(",", "."))]
    m = re.search(r"время \{([\d, ]+)\}", kol)
    vremena = [int(x) for x in m[1].split(",")] if m else [int(re.search(r"время (\d+)", kol)[1])]
    return okna, porogi, vremena, int(re.search(r"— (\d+) членов", kol)[1])


def ozhidanie(fid, rows):
    """Ожидаемое содержимое карточки: (okna, porogi, vremena, storony, trend, dividendy, baza) по тексту строки (F05–F08 — от строки F03 и слов столбца)."""
    kol = rows[fid][1]
    okna, porogi, vremena, _ = razbor_setki(rows["F03"][1] if re.search(r"\bF03\b", kol) else kol)       # F05–F08 — «F03, …» в тексте строки
    storony = "obe" if "обе стороны" in kol else "dlinnye"
    trend = "net" if "без фильтра тренда" in kol else "po_trendu"
    div = "`dividendy = true`" in kol
    baza = "cena" if "`vhod.baza = cena`" in kol else "otnositelno_indeksa"
    return okna, porogi, vremena, storony, trend, div, baza


def pravila(sid, ozh):
    okna, porogi, vremena, storony, trend, _, baza = ozh
    ans = {k: v for k, v in (("vhod.okno", okna), ("vhod.porog", porogi), ("vyhod.max_bar", vremena)) if len(v) > 1}
    return {
        "tf_signala": "1d", "tf_vhoda": "1d", "sessii": "osnovnaya", "napravleniya": storony,
        "vhod": {"okno": okna[0], "porog": porogi[0], "razvorot": False, "baza": baza},
        "trend": {"rezhim": trend, "tf": "1d", "okno": 200, "naklon": False},
        "vyhod": {"srednyaya": {"tip": "z", "z": 0.5} if sid == "S1" else {"tip": "peresechenie"}, "atr_okno": 14, "pauza": 0, "max_bar": vremena[0]},
        "parametry": {"rezhim": "postoyannye"}, "ansambl": ans}


def zag(vid):
    return json.loads((VAR / f"{vid}.json").read_text(encoding="utf-8"))


def sverit(fid, j, rows):
    """Список расхождений карточки j (dict) с ожиданием по тексту карточки 6. Пусто — равна."""
    sem, kol = rows[fid]
    ozh = ozhidanie(fid, rows)
    bad = []
    if j.get("id") != fid:
        bad.append("id")
    if j.get("semejstvo") != sem:
        bad.append("semejstvo")
    if j.get("ogovorka") != OGOV:
        bad.append("ogovorka")
    op = j.get("opisanie", "")
    if fid not in op or "`den = osnovnaya`" not in op or kol not in op:
        bad.append("opisanie")
    if j.get("den") != "osnovnaya":
        bad.append("den")
    if j.get("dividendy") != ozh[5]:
        bad.append("dividendy")
    for sid in ("S1", "S2"):
        if j.get(sid) != pravila(sid, ozh):
            bad.append(sid)
    for k in sorted(set(j) - {"id", "opisanie", "semejstvo", "ogovorka", "dividendy", "den", "S1", "S2"}):
        bad.append(k)
    return bad


def test_tablica_8_strok_semejstva_i_obshchie_polya():
    rows, t = tablica(), tekst()
    assert list(rows) == IDS and {k: v[0] for k, v in rows.items()} == SEMEJSTVA
    for fid in IDS:                                                    # число членов из текста строки — по произведению длин списков, как в JSON
        okna, porogi, vremena, n = razbor_setki(rows["F03"][1] if re.search(r"\bF03\b", rows[fid][1]) else rows[fid][1])
        assert n == CHLENOV[fid] == len(okna) * len(porogi) * len(vremena), fid
    assert "Попытки № 281–296 (8 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 281" in t
    obshchie = t.split("## Общие для всех вариантов", 1)[1].split("## Варианты", 1)[0]
    for s in ("`den = osnovnaya`", "1d / 1d", "только длинные", "`vhod.baza = otnositelno_indeksa`", "выход |z| < 0,5", "выход — пересечение средней",
              "`po_trendu` 1d 200 по цене бумаги", "`atr_okno` 14", "`dividendy = false`", "окно {20, 50, 100}, порог {1,5; 2,0; 2,5}, время {5, 10}"):
        assert s in obshchie, s


@pytest.mark.parametrize("fid", IDS)
def test_f_ravna_tablice_kartochki_i_gruzitsya(fid):
    rows = tablica()
    j = zag(fid)
    assert sverit(fid, j, rows) == [], fid
    v = variant.zagruzit(VAR / f"{fid}.json")
    assert v.id == fid and v.den == "osnovnaya" and v.semejstvo == SEMEJSTVA[fid]
    assert len(variant.chleny(v.S1)) == len(variant.chleny(v.S2)) == CHLENOV[fid]
    okna, porogi, vremena, *_ = ozhidanie(fid, rows)
    ozh_chleny = {(o, p, m) for o in okna for p in porogi for m in vremena}
    for sid in ("S1", "S2"):
        ch = variant.chleny(getattr(v, sid))
        assert {(c.vhod.okno, c.vhod.porog, c.vyhod.max_bar) for c in ch} == ozh_chleny and len(ch) == len(ozh_chleny)
        assert all(c.ansambl is None and c.tf_signala == c.tf_vhoda == "1d" and c.parametry.rezhim == "postoyannye" for c in ch)
        assert (getattr(v, sid).vhod.okno, getattr(v, sid).vhod.porog, getattr(v, sid).vyhod.max_bar) == (okna[0], porogi[0], vremena[0])   # база — первые значения


def test_osobye_stroki_po_tekstu_karty():
    z = lambda e: variant.zagruzit(VAR / f"{e}.json")
    assert z("F01").S1.vyhod.max_bar == 5 and z("F01").S1.ansambl == {"vhod.okno": [20, 50, 100], "vhod.porog": [1.5, 2.0, 2.5]}
    assert z("F02").S2.vyhod.max_bar == 10 and "vyhod.max_bar" not in z("F02").S2.ansambl
    assert z("F03").S1.ansambl == {"vhod.okno": [20, 50, 100], "vhod.porog": [1.5, 2.0, 2.5], "vyhod.max_bar": [5, 10]}
    assert z("F04").S1.vhod.porog == 2.0 and z("F04").S1.ansambl == {"vhod.okno": [20, 50, 100], "vyhod.max_bar": [5, 10]}
    assert z("F05").S1.napravleniya == z("F05").S2.napravleniya == "obe" and z("F05").S1.trend.rezhim == "po_trendu" and z("F05").S1.trend.okno == 200
    assert z("F06").S1.trend.rezhim == z("F06").S2.trend.rezhim == "net"
    assert z("F07").dividendy and not any(z(e).dividendy for e in IDS if e != "F07")
    assert z("F08").S1.vhod.baza == z("F08").S2.vhod.baza == "cena" and z("F03").S1.vhod.baza == "otnositelno_indeksa"
    assert all(z(e).S1.napravleniya == "dlinnye" for e in IDS if e != "F05")
    assert all(z(e).S1.vyhod.srednyaya.tip == "z" and z(e).S2.vyhod.srednyaya.tip == "peresechenie" for e in IDS)
    assert len({variant.hesh(z(e)) for e in IDS}) == 8
    assert all(z(e).S1.ansambl == z(e).S2.ansambl for e in IDS)


def test_spisok_kartochki_kruga_6():
    k = json.loads((VAR / "KARTOCHKA_6.json").read_text(encoding="utf-8"))
    assert k == {"karta": 6, "varianty": IDS, "popytka_nachalo": 281}
    assert sorted(p.stem for p in VAR.glob("F[0-9][0-9].json")) == IDS
    assert k["popytka_nachalo"] + 2 * len(IDS) - 1 == 296


def test_myutanty_kartochek_pojmany():
    rows = tablica()
    j = zag("F03")
    assert sverit("F03", j, rows) == []

    def mut(f, fid="F03", ozhid=["S1"]):
        m = copy.deepcopy(zag(fid))
        f(m)
        assert sverit(fid, m, rows) == ozhid, f
    mut(lambda m: m["S1"]["ansambl"]["vhod.okno"].remove(50))
    mut(lambda m: m["S2"]["ansambl"].__setitem__("vhod.porog", [1.5, 2.0]), ozhid=["S2"])
    mut(lambda m: m["S1"]["ansambl"].pop("vyhod.max_bar"))
    mut(lambda m: m["S1"]["ansambl"].__setitem__("vyhod.max_bar", [5, 15]))
    mut(lambda m: m["S1"]["vhod"].__setitem__("okno", 50))
    mut(lambda m: m["S1"]["vhod"].__setitem__("porog", 2.0))
    mut(lambda m: m["S1"]["vyhod"].__setitem__("max_bar", 10))
    mut(lambda m: m["S1"].__setitem__("napravleniya", "obe"))
    mut(lambda m: m["S1"]["trend"].__setitem__("okno", 100))
    mut(lambda m: m["S1"]["trend"].__setitem__("rezhim", "net"))
    mut(lambda m: m["S1"]["vhod"].__setitem__("baza", "cena"))
    mut(lambda m: m["S1"]["vyhod"].__setitem__("srednyaya", {"tip": "peresechenie"}))
    mut(lambda m: m["S1"].__setitem__("ansambl", None))
    mut(lambda m: m.__setitem__("dividendy", True), ozhid=["dividendy"])
    mut(lambda m: m.__setitem__("den", "fajl"), ozhid=["den"])
    mut(lambda m: m.__setitem__("semejstvo", "1d_otn"), ozhid=["semejstvo"])
    mut(lambda m: m.__setitem__("ogovorka", ""), ozhid=["ogovorka"])
    mut(lambda m: m.__setitem__("id", "F04"), ozhid=["id"])
    mut(lambda m: m.__setitem__("lishnee", 1), ozhid=["lishnee"])
    assert sverit("F03", zag("F04"), rows) != []                      # карточка другого варианта
    mut(lambda m: m["S2"].__setitem__("napravleniya", "dlinnye"), "F05", ["S2"])
    mut(lambda m: m["S1"]["trend"].__setitem__("rezhim", "po_trendu"), "F06", ["S1"])
    mut(lambda m: m["S1"]["vhod"].__setitem__("baza", "otnositelno_indeksa"), "F08", ["S1"])
    mut(lambda m: m.__setitem__("dividendy", False), "F07", ["dividendy"])
    mut(lambda m: m["S1"]["ansambl"].__setitem__("vhod.porog", [2.0]), "F04", ["S1"])
