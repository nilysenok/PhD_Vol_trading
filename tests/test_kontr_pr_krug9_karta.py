"""K15-9a, круг 9: 26 карточек `varianty/I01.json … I26.json` равны таблицам и разделу «Общие» `KARTOCHKA_9.md`; все 26 вариантов читаются загрузчиком
движка; список и два ключа карточки круга; толкования Р106… записаны. Ожидание строится из текста карточки (разбор таблиц), не из JSON.
Счёта нет: только `variant.zagruzit`, `variant.chleny`, `variant.hesh`. Мутанты: подмена окна, порога, времени, базы, группировки, фильтра рынка,
режима, ансамбля, стопа, цели, объёма, выхода, семейства, den, dividendy, лишний ключ — ловятся."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_9.md"
VAR = DOC / "varianty"
IDS = [f"I{i:02d}" for i in range(1, 27)]
OGOV_DEN = "дневной вариант: см. оговорку KARTOCHKA_9"
BAZA = {"индекс": ("otnositelno_indeksa", None), "отрасль": ("otnositelno_gruppy", "otrasli")}
BAZY_I = {"otnositelno_indeksa", "otnositelno_gruppy", "dohodnost_otn"}


def tekst():
    return KARTA.read_text(encoding="utf-8")


def chislo(s):
    return float(s.replace(",", "."))


def spisok(s):
    """«{2,0; 2,5}» → [2.0, 2.5]; «{50, 100}» → [50.0, 100.0]; «2,0» → None (не ось)."""
    return [chislo(x) for x in re.findall(r"\d+(?:,\d+)?", s)] if "{" in s else None


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def tablicy():
    """{id: dict(...)} — из таблиц раздела «Варианты» карточки (по заголовкам блоков и строкам)."""
    razdel = "\n" + tekst().split("\n## Варианты\n")[1].split("\n## Шаги")[0]
    r = {}
    for blok in razdel.split("\n### ")[1:]:
        zag_, *strok = blok.split("\n")
        b = zag_[0]
        sem = re.search(r"семейство `(\w+)`", zag_)[1]
        for ln in strok:
            if not re.match(r"^\| I\d\d \|", ln):
                continue
            c = kletki(ln)
            row = dict(sem=sem, net=False, rynok=None, vmax=None, vmin=None, ans=None, stop=None, cel=None, obem=None, gruppy=None)
            gen = re.search(r"окно (\d+)(?:, порог ([\d,]+))?, время (\d+)", zag_) if b in "ЕЖ" else None
            if b == "А":                                                          # id | база | окно | порог | время
                row.update(baza=BAZA[c[1]], okno=int(c[2]), porog=chislo(c[3]), vremya=int(c[4]))
            elif b == "Б":                                                        # + окно средней индекса
                row.update(baza=BAZA[c[1]], okno=int(c[2]), porog=chislo(c[3]), vremya=int(c[4]), rynok=int(c[5]))
            elif b == "В":                                                        # + условие
                m = re.search(r"`dop\.rezhim_vol_(max|min) = ([\d.]+)`", c[5])
                row.update(baza=BAZA[c[1]], okno=int(c[2]), porog=chislo(c[3]), vremya=int(c[4]), **{"v" + m[1]: float(m[2])})
            elif b == "Г":                                                        # id | окно | порог | время | членов | отличие
                ax = {"vhod.okno": spisok(c[1]), "vhod.porog": spisok(c[2]), "vyhod.max_bar": spisok(c[3])}
                ans = {k: v for k, v in ax.items() if v}
                n = 1
                for v in ans.values():
                    n *= len(v)
                assert n == int(c[4]), c
                base = {"vhod.okno": (ax["vhod.okno"] or [chislo(c[1])])[0], "vhod.porog": (ax["vhod.porog"] or [chislo(c[2])])[0],
                        "vyhod.max_bar": (ax["vyhod.max_bar"] or [chislo(c[3])])[0]}
                m = re.search(r"фильтр рынка \(индекс выше (\d+)-дневной", c[5])
                row.update(baza=BAZA["отрасль"], okno=int(base["vhod.okno"]), porog=base["vhod.porog"], vremya=int(base["vyhod.max_bar"]),
                           ans={k: [int(x) if k != "vhod.porog" else x for x in v] for k, v in ans.items()}, rynok=int(m[1]) if m else None)
            elif b == "Д":                                                        # id | база | окно | порог | время | стоп | цель
                row.update(baza=BAZA[c[1]], okno=int(c[2]), porog=chislo(c[3]), vremya=int(c[4]), stop=float(c[5].split()[0]),
                           cel=None if c[6] == "—" else float(c[6].split()[0]))
            elif b in "ЕЖ":
                row.update(baza=BAZA["отрасль"], okno=int(gen[1]), porog=chislo(gen[2]) if gen[2] else None, vremya=int(gen[3]))
                if b == "Е":
                    m = re.fullmatch(r"`obem\.(min|max)_obem`: окно (\d+), доля ([\d,]+) .*", c[1])
                    row["obem"] = (m[1], int(m[2]), chislo(m[3]))
                else:
                    row["porog"] = chislo(c[1])
            else:                                                                 # З: id | порог | отличие
                assert b == "З", b
                m = re.search(r"фильтр рынка \(индекс выше (\d+)-дневной", c[2])
                row.update(baza=("dohodnost_otn", None), okno=int(re.search(r"окно σ (\d+)", zag_)[1]), porog=chislo(c[1]),
                           vremya=int(re.search(r"времени (\d+)\)", zag_)[1]), net=True, rynok=int(m[1]) if m else None)
            assert c[0] not in r
            r[c[0]] = row
    return r


def ozhidanie(row, tip_vyhoda):
    """Набор правил (S1 или S2) по строке карточки и разделу «Общие»: 1d/1d, den = osnovnaya, длинные, тренд 1d окно 200."""
    vhod = {"okno": row["okno"], "porog": row["porog"], "razvorot": False, "baza": row["baza"][0]}
    if row["baza"][1]:
        vhod["gruppy"] = row["baza"][1]
    vyhod = {"srednyaya": {"tip": "z", "z": 0.5} if tip_vyhoda == "z" else {"tip": tip_vyhoda}, "atr_okno": 14, "pauza": 0, "max_bar": row["vremya"]}
    if row["stop"]:
        vyhod["stop_atr"] = row["stop"]
    if row["cel"]:
        vyhod["cel_atr"] = row["cel"]
    s = {"tf_signala": "1d", "tf_vhoda": "1d", "sessii": "osnovnaya", "napravleniya": "dlinnye", "vhod": vhod,
         "trend": {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False}, "vyhod": vyhod, "parametry": {"rezhim": "postoyannye"}}
    if row["rynok"]:
        s["rynok"] = {"rezhim": "vyshe", "tf": "1d", "okno": row["rynok"]}
    if row["vmax"] or row["vmin"]:
        s["dop"] = {"rezhim_vol_" + k: row[v] for k, v in (("max", "vmax"), ("min", "vmin")) if row[v]}
    if row["obem"]:
        s["obem"] = {row["obem"][0] + "_obem": {"okno": row["obem"][1], "doli": row["obem"][2]}}
    if row["ans"]:
        s["ansambl"] = row["ans"]
    return s


def zag(hid, papka=VAR):
    return json.loads((papka / f"{hid}.json").read_text(encoding="utf-8"))


def sverit(hid, j, rows):
    """Список расхождений карточки j (dict) с ожиданием из таблицы карточки. Пусто — равна."""
    row, bad = rows[hid], []
    if j.get("id") != hid:
        bad.append("id")
    if j.get("semejstvo") != row["sem"]:
        bad.append("semejstvo")
    if j.get("ogovorka") != OGOV_DEN:
        bad.append("ogovorka")
    op = j.get("opisanie", "")
    if hid not in op or "`den = osnovnaya`" not in op or row["sem"] not in op:
        bad.append("opisanie")
    if j.get("den") != "osnovnaya":
        bad.append("den")
    if j.get("dividendy") is not True:
        bad.append("dividendy")
    tip1, tip2 = ("net", "net") if row["net"] else ("z", "peresechenie")
    if j.get("S1") != ozhidanie(row, tip1):
        bad.append("S1")
    if j.get("S2") != ozhidanie(row, tip2):
        bad.append("S2")
    if set(j) - {"id", "opisanie", "semejstvo", "ogovorka", "dividendy", "den", "S1", "S2"}:
        bad.append("lishnee")
    return bad


def test_tablica_26_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = tekst()
    assert "Попытки № 401–452 (26 вариантов × 2 исполнения)" in t and "`popytka_nachalo` 401" in t
    assert "`den = osnovnaya`" in t and "выход S1 `z` при |z| < 0,5, S2 `peresechenie`" in t and "тренд `po_trendu`, 1d, 200" in t
    sem = lambda a, b: {rows[f"I{i:02d}"]["sem"] for i in range(a, b + 1)}
    assert [sem(*p) for p in ((1, 5), (6, 10), (11, 13), (14, 16), (17, 20), (21, 22), (23, 24), (25, 26))] == [
        {"1d_korotko_div"}, {"1d_rynok_div"}, {"1d_rezhim_div"}, {"1d_otrasl_ans_div"}, {"1d_stop_div"}, {"1d_obem_div"},
        {"1d_otrasl_div"}, {"1d_padenie_div"}]
    g = lambda k: [rows[h][k] for h in IDS]
    assert g("okno")[:13] == [50, 50, 50, 100, 100, 50, 50, 100, 50, 100, 100, 100, 50] and g("vremya")[:5] == [3, 2, 3, 5, 3]
    assert g("rynok")[:10] == [None] * 5 + [200, 200, 200, 100, 100] and g("rynok")[15] == 200 and g("rynok")[24] == 200
    assert [rows[h]["vmax"] for h in IDS[10:13]] == [1.0, None, 1.0] and rows["I12"]["vmin"] == 1.0
    assert [rows[h]["stop"] for h in IDS[16:20]] == [2.0, 3.0, 2.0, 2.0] and [rows[h]["cel"] for h in IDS[16:20]] == [None, None, None, 4.0]
    assert rows["I21"]["obem"] == ("min", 20, 1.5) and rows["I22"]["obem"] == ("max", 20, 1.0)
    assert g("porog")[22:] == [2.5, 3.0, 2.5, 3.0] and g("vremya")[24:] == [5, 5] and g("okno")[24:] == [60, 60]
    assert all(rows[h]["baza"][0] in BAZY_I for h in IDS) and all(rows[h]["net"] for h in ("I25", "I26"))


@pytest.mark.parametrize("hid", IDS)
def test_i_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True
    assert v.S1.tf_signala == v.S1.tf_vhoda == v.S2.tf_signala == v.S2.tf_vhoda == "1d"
    assert v.S1.vhod.baza == v.S2.vhod.baza and v.S1.vhod.gruppy == v.S2.vhod.gruppy and v.S1.rynok == v.S2.rynok and v.S1.ansambl == v.S2.ansambl


def test_osobye_stroki_po_tekstu_karty():
    z = lambda h: variant.zagruzit(VAR / f"{h}.json")
    assert (z("I01").S1.vhod.baza, z("I01").S1.vhod.gruppy, z("I03").S2.vhod.gruppy, z("I02").S1.vyhod.max_bar) == ("otnositelno_indeksa", "", "otrasli", 2)
    assert (z("I09").S1.rynok.okno, z("I10").S2.rynok.okno, z("I06").S1.rynok.rezhim, z("I05").S1.rynok.rezhim) == (100, 100, "vyshe", "net")
    assert (z("I11").S1.dop.rezhim_vol_max, z("I11").S1.dop.rezhim_vol_min, z("I12").S2.dop.rezhim_vol_min, z("I12").S2.dop.rezhim_vol_max) == (1.0, None, 1.0, None)
    assert (z("I17").S1.vyhod.stop_atr, z("I17").S1.vyhod.cel_atr, z("I18").S2.vyhod.stop_atr, z("I20").S2.vyhod.cel_atr) == (2.0, None, 3.0, 4.0)
    assert (z("I21").S1.obem.min_obem.doli, z("I21").S1.obem.max_obem, z("I22").S2.obem.max_obem.doli, z("I22").S2.obem.min_obem) == (1.5, None, 1.0, None)
    assert all(z(h).S1.vyhod.srednyaya.tip == z(h).S2.vyhod.srednyaya.tip == "net" for h in ("I25", "I26"))
    assert z("I25").S1.rynok.okno == 200 and z("I26").S1.rynok.rezhim == "net" and z("I25").S1.vhod.baza == "dohodnost_otn"
    assert all(z(h).S1.rynok.rezhim == "net" for h in IDS if h not in ("I06", "I07", "I08", "I09", "I10", "I16", "I25"))
    assert all((z(h).S1.ansambl is not None) == (h in ("I14", "I15", "I16")) for h in IDS)


def test_ansambli_chleny_i_bazovye_znacheniya():
    for hid, n, osi in (("I14", 8, (2, 2, 2)), ("I15", 6, (3, 1, 2)), ("I16", 8, (2, 2, 2))):
        v = variant.zagruzit(VAR / f"{hid}.json")
        for s in (v.S1, v.S2):
            ch = variant.chleny(s)
            kombo = {(c.vhod.okno, c.vhod.porog, c.vyhod.max_bar) for c in ch}
            assert len(ch) == len(kombo) == n, hid
            assert (len({k[0] for k in kombo}), len({k[1] for k in kombo}), len({k[2] for k in kombo})) == osi
            assert all(c.vhod.baza == "otnositelno_gruppy" and c.vhod.gruppy == "otrasli" for c in ch)
            assert all((c.rynok.rezhim, c.rynok.okno) == (("vyshe", 200) if hid == "I16" else ("net", c.rynok.okno)) for c in ch)
    z = {h: variant.zagruzit(VAR / f"{h}.json").S1 for h in ("I14", "I15", "I16")}
    assert (z["I14"].vhod.okno, z["I14"].vhod.porog, z["I14"].vyhod.max_bar) == (50, 2.0, 5)
    assert (z["I15"].vhod.okno, z["I15"].vhod.porog, z["I15"].vyhod.max_bar) == (20, 2.0, 5) and "vhod.porog" not in z["I15"].ansambl
    assert {c.vhod.okno for c in variant.chleny(z["I15"])} == {20, 50, 100} and {c.vhod.porog for c in variant.chleny(z["I15"])} == {2.0}


def test_heshi_26_razlichny_i_otlichny_ot_e_g_h():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 26
    chuzhie = {variant.hesh(variant.zagruzit(p)) for p in VAR.glob("[EGH]*.json")}
    assert len(chuzhie) >= 52 and not (set(h.values()) & chuzhie)


def test_spisok_i_klyuchi_kartochki_kruga_9():
    k = json.loads((VAR / "KARTOCHKA_9.json").read_text(encoding="utf-8"))
    assert k == {"karta": 9, "varianty": IDS, "popytka_nachalo": 401, "opredelenie": "s_dividendami", "shkala": "kalendarnaya"}
    assert len(k["varianty"]) == 26 and sorted(p.stem for p in VAR.glob("I[0-9][0-9].json")) == IDS


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_9_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(106, 106 + len(nomera))) and len(nomera) >= 8
    for tema in ("Фильтр рынка", "rezhim_vol_max", "rezhim_vol_min", "Ансамбль", "первые значения", "stop_atr", "cel_atr", "min_obem", "max_obem",
                 "tip = net", "K21", "Семейства", "Р1–Р105"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    cases = [
        ("I01", lambda m: m["S1"]["vhod"].__setitem__("okno", 100), ["S1"]),
        ("I01", lambda m: m["S2"]["vhod"].__setitem__("porog", 2.5), ["S2"]),
        ("I01", lambda m: m["S1"]["vyhod"].__setitem__("max_bar", 5), ["S1"]),
        ("I01", lambda m: m["S2"]["vhod"].__setitem__("baza", "otnositelno_gruppy"), ["S2"]),
        ("I03", lambda m: m["S1"]["vhod"].__delitem__("gruppy"), ["S1"]),
        ("I01", lambda m: m["S1"]["trend"].__setitem__("okno", 150), ["S1"]),
        ("I01", lambda m: m["S2"].__setitem__("napravleniya", "obe"), ["S2"]),
        ("I01", lambda m: m.__setitem__("den", "fajl"), ["den"]),
        ("I01", lambda m: m.__setitem__("dividendy", False), ["dividendy"]),
        ("I01", lambda m: m.__setitem__("semejstvo", "1d_rynok_div"), ["semejstvo"]),
        ("I01", lambda m: m.__setitem__("id", "I02"), ["id"]),
        ("I01", lambda m: m.__setitem__("lishnee", 1), ["lishnee"]),
        ("I06", lambda m: m["S1"]["rynok"].__setitem__("okno", 100), ["S1"]),
        ("I09", lambda m: m["S2"]["rynok"].__setitem__("rezhim", "nizhe"), ["S2"]),
        ("I06", lambda m: m["S2"].__delitem__("rynok"), ["S2"]),
        ("I11", lambda m: m["S1"]["dop"].__setitem__("rezhim_vol_max", 1.2), ["S1"]),
        ("I11", lambda m: m["S2"].__setitem__("dop", {"rezhim_vol_min": 1.0}), ["S2"]),
        ("I12", lambda m: m["S1"].__setitem__("dop", {"rezhim_vol_max": 1.0}), ["S1"]),
        ("I13", lambda m: m["S2"].__delitem__("dop"), ["S2"]),
        ("I14", lambda m: m["S1"]["ansambl"].__setitem__("vhod.okno", [20, 100]), ["S1"]),
        ("I14", lambda m: m["S2"]["ansambl"].__delitem__("vyhod.max_bar"), ["S2"]),
        ("I14", lambda m: m["S1"]["vhod"].__setitem__("okno", 100), ["S1"]),
        ("I15", lambda m: m["S2"]["ansambl"].__setitem__("vhod.porog", [2.0, 2.5]), ["S2"]),
        ("I15", lambda m: m["S1"]["ansambl"].__setitem__("vhod.okno", [20, 50]), ["S1"]),
        ("I16", lambda m: m["S1"].__delitem__("rynok"), ["S1"]),
        ("I14", lambda m: m["S1"].__setitem__("rynok", {"rezhim": "vyshe", "tf": "1d", "okno": 200}), ["S1"]),
        ("I17", lambda m: m["S1"]["vyhod"].__setitem__("stop_atr", 3.0), ["S1"]),
        ("I17", lambda m: m["S2"]["vyhod"].__delitem__("stop_atr"), ["S2"]),
        ("I17", lambda m: m["S1"]["vyhod"].__setitem__("cel_atr", 4.0), ["S1"]),
        ("I20", lambda m: m["S2"]["vyhod"].__setitem__("cel_atr", 3.0), ["S2"]),
        ("I20", lambda m: m["S1"]["vyhod"].__delitem__("cel_atr"), ["S1"]),
        ("I21", lambda m: m["S1"]["obem"]["min_obem"].__setitem__("doli", 1.0), ["S1"]),
        ("I21", lambda m: m["S2"].__setitem__("obem", {"max_obem": {"okno": 20, "doli": 1.5}}), ["S2"]),
        ("I22", lambda m: m["S2"]["obem"]["max_obem"].__setitem__("okno", 5), ["S2"]),
        ("I22", lambda m: m["S1"].__delitem__("obem"), ["S1"]),
        ("I24", lambda m: m["S1"]["vhod"].__setitem__("porog", 2.5), ["S1"]),
        ("I25", lambda m: m["S1"]["vyhod"].__setitem__("srednyaya", {"tip": "z", "z": 0.5}), ["S1"]),
        ("I25", lambda m: m["S2"]["vyhod"].__setitem__("srednyaya", {"tip": "peresechenie"}), ["S2"]),
        ("I25", lambda m: m["S2"].__delitem__("rynok"), ["S2"]),
        ("I26", lambda m: m["S1"].__setitem__("rynok", {"rezhim": "vyshe", "tf": "1d", "okno": 200}), ["S1"]),
        ("I26", lambda m: m["S2"]["vhod"].__setitem__("okno", 90), ["S2"]),
        ("I26", lambda m: m["S1"]["vhod"].__setitem__("baza", "dohodnost"), ["S1"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    assert sverit("I01", zag("I02"), rows) != []                                       # карточка другого варианта
