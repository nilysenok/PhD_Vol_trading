"""K15-10a, круг 10: 24 карточки `varianty/J01.json … J24.json` равны таблицам и разделу «Общие» `KARTOCHKA_10.md`; все 24 варианта читаются загрузчиком
движка; список и два ключа карточки круга; толкования Р116… записаны. Ожидание строится из текста карточки (разбор таблиц), не из JSON.
Счёта нет: только `variant.zagruzit`, `variant.chleny`, `variant.hesh`. Мутанты: подмена окна, порога, времени, фильтра рынка, тренда, ансамбля,
отбора, беты, cena_z, режима, выхода, семейства, den, dividendy, лишний ключ — ловятся."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import variant

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_10.md"
VAR = DOC / "varianty"
IDS = [f"J{i:02d}" for i in range(1, 25)]
OGOV_DEN = "дневной вариант: см. оговорку KARTOCHKA_10"
OSI = {"vhod.okno": "okno", "vhod.porog": "porog", "vyhod.max_bar": "vremya"}


def tekst():
    return KARTA.read_text(encoding="utf-8")


def chislo(s):
    return float(s.replace(",", "."))


def spisok(s):
    """«{1,5; 2,0; 2,5}» → [1.5, 2.0, 2.5]; «{20, 50, 100}» → [20.0, 50.0, 100.0]; «5» → None (не ось)."""
    return [chislo(x) for x in re.findall(r"\d+(?:,\d+)?", s)] if "{" in s else None


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def bazovaya(**kw):
    """Строка по разделу «Общие» (I06): индекс, окно 50, порог 2,0, время 5, тренд 200, фильтр рынка 200."""
    row = dict(okno=50, porog=2.0, vremya=5, rynok=200, trend=True, ans=None, nsil=None, beta=None, cena=None, vmax=None, vmin=None, tip_net=False)
    row.update(kw)
    return row


def otlichie(txt):
    """Разбор ячейки «отличие от I06» → поля строки."""
    f = {}
    if "dop.cena_z" in txt:
        m = re.search(r"окно (\d+), порог (\d+(?:,\d+)?)", txt)
        f["cena"] = (int(m[1]), chislo(m[2]))
        return f
    m = re.search(r"`dop\.rezhim_vol_(max|min) = ([\d.]+)`", txt)
    if m:
        f["v" + m[1]] = float(m[2])
        return f
    m = re.search(r"выход только по времени (\d+)", txt)
    if m:
        f.update(tip_net=True, vremya=int(m[1]))
        return f
    if (m := re.search(r"окно средней индекса (\d+)", txt)):
        f["rynok"] = int(m[1])
    elif (m := re.search(r"окно (\d+)", txt)):
        f["okno"] = int(m[1])
    if (m := re.search(r"порог (\d+(?:,\d+)?)", txt)):
        f["porog"] = chislo(m[1])
    if (m := re.search(r"время (\d+)", txt)):
        f["vremya"] = int(m[1])
    if "без фильтра тренда" in txt:
        f["trend"] = False
    if (m := re.search(r"(\d+) сильнейших", txt)):
        f["nsil"] = int(m[1])
    return f


def tablicy():
    """{id: dict(...)} — из таблиц раздела «Варианты» карточки (по заголовкам блоков и строкам)."""
    razdel = "\n" + tekst().split("\n## Варианты\n")[1].split("\n## Шаги")[0]
    r = {}
    for blok in razdel.split("\n### ")[1:]:
        zag_, *strok = blok.split("\n")
        b = zag_[0]
        sem = re.search(r"семейство `(\w+)`", zag_)[1]
        for ln in strok:
            if not re.match(r"^\| J\d\d \|", ln):
                continue
            c = kletki(ln)
            if b in "АБГЕ":                                                       # id | отличие от I06
                row = bazovaya(**otlichie(c[1]))
            elif b == "В":                                                        # id | окно | порог | время | членов | отличие
                ax = {"vhod.okno": spisok(c[1]), "vhod.porog": spisok(c[2]), "vyhod.max_bar": spisok(c[3])}
                ans = {k: v for k, v in ax.items() if v}
                n = 1
                for v in ans.values():
                    n *= len(v)
                assert n == int(c[4]), c
                base = {k: (ax[k] or [chislo({"vhod.okno": c[1], "vhod.porog": c[2], "vyhod.max_bar": c[3]}[k])])[0] for k in ax}
                row = bazovaya(okno=int(base["vhod.okno"]), porog=base["vhod.porog"], vremya=int(base["vyhod.max_bar"]),
                               ans={k: [int(x) if k != "vhod.porog" else x for x in v] for k, v in ans.items()},
                               trend="без фильтра тренда" not in c[5])
            else:                                                                 # Д: id | окно | порог | время
                assert b == "Д", b
                row = bazovaya(okno=int(c[1]), porog=chislo(c[2]), vremya=int(c[3]), beta=int(re.search(r"`beta_okno` (\d+)", zag_)[1]))
            row["sem"] = sem
            assert c[0] not in r
            r[c[0]] = row
    return r


def ozhidanie(row, tip_vyhoda):
    """Набор правил (S1 или S2) по строке карточки и разделу «Общие»: 1d/1d, den = osnovnaya, длинные."""
    vhod = {"okno": row["okno"], "porog": row["porog"], "razvorot": False, "baza": "ostatok_beta" if row["beta"] else "otnositelno_indeksa"}
    if row["beta"]:
        vhod["beta_okno"] = row["beta"]
    tip = "net" if row["tip_net"] else tip_vyhoda
    vyhod = {"srednyaya": {"tip": "z", "z": 0.5} if tip == "z" else {"tip": tip}, "atr_okno": 14, "pauza": 0, "max_bar": row["vremya"]}
    trend = {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False} if row["trend"] else {"rezhim": "net"}
    s = {"tf_signala": "1d", "tf_vhoda": "1d", "sessii": "osnovnaya", "napravleniya": "dlinnye", "vhod": vhod, "trend": trend,
         "rynok": {"rezhim": "vyshe", "tf": "1d", "okno": row["rynok"]}, "vyhod": vyhod, "parametry": {"rezhim": "postoyannye"}}
    if row["vmax"] or row["vmin"]:
        s["dop"] = {"rezhim_vol_" + k: row[v] for k, v in (("max", "vmax"), ("min", "vmin")) if row[v]}
    if row["cena"]:
        s["dop"] = {"cena_z": {"okno": row["cena"][0], "porog": row["cena"][1]}}
    if row["nsil"]:
        s["otbor"] = {"n_sil": row["nsil"], "sila": "z" if tip_vyhoda == "z" else "vyhod"}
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
    if j.get("S1") != ozhidanie(row, "z"):
        bad.append("S1")
    if j.get("S2") != ozhidanie(row, "peresechenie"):
        bad.append("S2")
    if set(j) - {"id", "opisanie", "semejstvo", "ogovorka", "dividendy", "den", "S1", "S2"}:
        bad.append("lishnee")
    return bad


def test_tablica_24_strok_i_semejstva():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = tekst()
    assert "Попытки № 453–500 (24 варианта × 2 исполнения)" in t and "`popytka_nachalo` 453" in t
    assert "`den = osnovnaya`" in t and "выход S1 `z` при |z| < 0,5, S2 `peresechenie`" in t and "тренд `po_trendu`, 1d, 200" in t
    assert "окно 50, порог 2,0" in t and "`rynok`: `vyshe`, `1d`, 200" in t and "`max_bar` 5" in t
    sem = lambda a, b: {rows[f"J{i:02d}"]["sem"] for i in range(a, b + 1)}
    assert [sem(*p) for p in ((1, 8), (9, 12), (13, 15), (16, 18), (19, 20), (21, 24))] == [
        {"1d_rynok_div"}, {"1d_rynok_bolshe_div"}, {"1d_rynok_ans_div"}, {"1d_rynok_otbor_div"}, {"1d_beta_rynok_div"}, {"1d_rynok_dop_div"}]
    g = lambda k: [rows[h][k] for h in IDS]
    assert g("okno")[:12] == [20, 100, 50, 50, 50, 50, 50, 50, 50, 50, 50, 20] and g("okno")[18:20] == [50, 50]
    assert g("porog")[:12] == [2.0, 2.0, 1.5, 2.5, 2.0, 2.0, 2.0, 2.0, 2.0, 1.5, 1.0, 1.5]
    assert g("vremya")[:8] == [5, 5, 5, 5, 10, 3, 5, 5] and g("vremya")[18:20] == [5, 10] and g("vremya")[23] == 5
    assert g("rynok")[6:8] == [300, 50] and set(g("rynok")[:6] + g("rynok")[8:]) == {200}
    assert [rows[h]["trend"] for h in IDS if not rows[h]["trend"]] == [False] * 3 and [h for h in IDS if not rows[h]["trend"]] == ["J09", "J10", "J15"]
    assert g("nsil")[15:18] == [3, 5, 3] and g("beta")[18:20] == [250, 250] and rows["J21"]["cena"] == (20, 1.0)
    assert (rows["J22"]["vmax"], rows["J22"]["vmin"], rows["J23"]["vmax"], rows["J23"]["vmin"]) == (1.0, None, None, 1.0)
    assert [h for h in IDS if rows[h]["tip_net"]] == ["J24"]
    assert [h for h in IDS if rows[h]["ans"]] == ["J13", "J14", "J15"]


@pytest.mark.parametrize("hid", IDS)
def test_j_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


@pytest.mark.parametrize("hid", IDS)
def test_zagruzka_dvizhkom(hid):
    v = variant.zagruzit(VAR / f"{hid}.json")
    assert v.id == hid and v.den == "osnovnaya" and v.dividendy is True
    assert v.S1.tf_signala == v.S1.tf_vhoda == v.S2.tf_signala == v.S2.tf_vhoda == "1d"
    assert v.S1.vhod.baza == v.S2.vhod.baza and v.S1.rynok == v.S2.rynok and v.S1.ansambl == v.S2.ansambl and v.S1.rynok.rezhim == "vyshe"


def test_osobye_stroki_po_tekstu_karty():
    z = lambda h: variant.zagruzit(VAR / f"{h}.json")
    assert (z("J07").S1.rynok.okno, z("J08").S2.rynok.okno, z("J01").S1.vhod.okno, z("J02").S2.vhod.okno) == (300, 50, 20, 100)
    assert (z("J09").S1.trend.rezhim, z("J10").S2.trend.rezhim, z("J15").S1.trend.rezhim, z("J11").S1.trend.rezhim) == ("net", "net", "net", "po_trendu")
    assert (z("J16").S1.otbor.n_sil, z("J16").S1.otbor.sila, z("J17").S2.otbor.n_sil, z("J18").S2.otbor.sila, z("J18").S1.vhod.porog) == (3, "z", 5, "vyhod", 1.5)
    assert (z("J19").S1.vhod.baza, z("J19").S2.vhod.beta_okno, z("J20").S1.vyhod.max_bar, z("J19").S1.rynok.okno) == ("ostatok_beta", 250, 10, 200)
    assert z("J20").S2.vyhod.max_bar == 10
    assert (z("J21").S1.dop.cena_z.okno, z("J21").S2.dop.cena_z.porog) == (20, 1.0)
    assert (z("J22").S1.dop.rezhim_vol_max, z("J22").S1.dop.rezhim_vol_min, z("J23").S2.dop.rezhim_vol_min, z("J23").S2.dop.rezhim_vol_max) == (1.0, None, 1.0, None)
    assert all(z("J24").__getattribute__(s).vyhod.srednyaya.tip == "net" and z("J24").__getattribute__(s).vyhod.max_bar == 5 for s in ("S1", "S2"))
    assert all((z(h).S1.ansambl is not None) == (h in ("J13", "J14", "J15")) for h in IDS)
    assert all(z(h).S1.vhod.baza == "otnositelno_indeksa" and z(h).S1.vhod.gruppy == "" for h in IDS if h not in ("J19", "J20"))


def test_ansambli_chleny_i_bazovye_znacheniya():
    for hid, n, osi, ax in (("J13", 9, (3, 3, 1), {"vhod.okno", "vhod.porog"}), ("J14", 9, (3, 1, 3), {"vhod.okno", "vyhod.max_bar"}),
                            ("J15", 9, (3, 3, 1), {"vhod.okno", "vhod.porog"})):
        v = variant.zagruzit(VAR / f"{hid}.json")
        for s in (v.S1, v.S2):
            assert set(s.ansambl) == ax, hid
            ch = variant.chleny(s)
            kombo = {(c.vhod.okno, c.vhod.porog, c.vyhod.max_bar) for c in ch}
            assert len(ch) == len(kombo) == n, hid
            assert (len({k[0] for k in kombo}), len({k[1] for k in kombo}), len({k[2] for k in kombo})) == osi
            assert all(c.vhod.baza == "otnositelno_indeksa" for c in ch)
            assert all((c.rynok.rezhim, c.rynok.okno) == ("vyshe", 200) for c in ch)
            assert all(c.trend.rezhim == ("net" if hid == "J15" else "po_trendu") for c in ch)
    z = {h: variant.zagruzit(VAR / f"{h}.json").S1 for h in ("J13", "J14", "J15")}
    assert [(z[h].vhod.okno, z[h].vhod.porog, z[h].vyhod.max_bar) for h in z] == [(20, 1.5, 5), (20, 2.0, 3), (20, 1.5, 5)]
    assert {c.vyhod.max_bar for c in variant.chleny(z["J14"])} == {3, 5, 10}
    assert {c.vhod.porog for c in variant.chleny(z["J13"])} == {1.5, 2.0, 2.5}


def test_heshi_24_razlichny_i_otlichny_ot_prezhnih():
    h = {g: variant.hesh(variant.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 24, sorted(h.items())
    prezhnie = [p for p in VAR.glob("*.json") if not p.stem.startswith(("J", "KARTOCHKA")) and "sborka" not in json.loads(p.read_text(encoding="utf-8"))]
    chuzhie = {variant.hesh(variant.zagruzit(p)) for p in prezhnie}
    assert len(prezhnie) >= 200 and len(chuzhie) >= 200
    assert not (set(h.values()) & chuzhie)


def test_spisok_i_klyuchi_kartochki_kruga_10():
    k = json.loads((VAR / "KARTOCHKA_10.json").read_text(encoding="utf-8"))
    assert k == {"karta": 10, "varianty": IDS, "popytka_nachalo": 453, "opredelenie": "s_dividendami", "shkala": "kalendarnaya"}
    assert len(k["varianty"]) == 24 and sorted(p.stem for p in VAR.glob("J[0-9][0-9].json")) == IDS


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_10_opredeleniya.md").read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(116, 116 + len(nomera))) and len(nomera) >= 10
    for tema in ("I06.json", "Без фильтра тренда", "Ансамбль", "первые значения", "vhod.okno", "vyhod.max_bar", "E11", "n_sil",
                 "ostatok_beta", "H01", "H02", "cena_z", "H17", "rezhim_vol_max", "rezhim_vol_min", "I11", "I12", "tip = net", "E13", "H27",
                 "Семейства", "Р1–Р115"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    cases = [
        ("J01", lambda m: m["S1"]["vhod"].__setitem__("okno", 50), ["S1"]),
        ("J03", lambda m: m["S2"]["vhod"].__setitem__("porog", 2.0), ["S2"]),
        ("J05", lambda m: m["S1"]["vyhod"].__setitem__("max_bar", 5), ["S1"]),
        ("J06", lambda m: m["S2"]["vyhod"].__setitem__("max_bar", 5), ["S2"]),
        ("J07", lambda m: m["S1"]["rynok"].__setitem__("okno", 200), ["S1"]),
        ("J08", lambda m: m["S2"].__delitem__("rynok"), ["S2"]),
        ("J01", lambda m: m["S2"]["rynok"].__setitem__("rezhim", "nizhe"), ["S2"]),
        ("J01", lambda m: m["S1"]["trend"].__setitem__("okno", 150), ["S1"]),
        ("J01", lambda m: m["S2"].__setitem__("napravleniya", "obe"), ["S2"]),
        ("J01", lambda m: m["S2"]["vhod"].__setitem__("baza", "otnositelno_gruppy"), ["S2"]),
        ("J01", lambda m: m.__setitem__("den", "fajl"), ["den"]),
        ("J01", lambda m: m.__setitem__("dividendy", False), ["dividendy"]),
        ("J01", lambda m: m.__setitem__("semejstvo", "1d_rynok_bolshe_div"), ["semejstvo"]),
        ("J01", lambda m: m.__setitem__("id", "J02"), ["id"]),
        ("J01", lambda m: m.__setitem__("lishnee", 1), ["lishnee"]),
        ("J09", lambda m: m["S1"].__setitem__("trend", {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False}), ["S1"]),
        ("J10", lambda m: m["S2"]["vhod"].__setitem__("porog", 2.0), ["S2"]),
        ("J11", lambda m: m["S1"]["vhod"].__setitem__("porog", 1.5), ["S1"]),
        ("J12", lambda m: m["S2"]["vhod"].__setitem__("okno", 50), ["S2"]),
        ("J13", lambda m: m["S1"]["ansambl"].__setitem__("vhod.okno", [20, 100]), ["S1"]),
        ("J13", lambda m: m["S2"]["ansambl"].__setitem__("vhod.porog", [1.5, 2.0]), ["S2"]),
        ("J13", lambda m: m["S2"]["ansambl"].__setitem__("vyhod.max_bar", [3, 5, 10]), ["S2"]),
        ("J13", lambda m: m["S1"]["vhod"].__setitem__("okno", 50), ["S1"]),
        ("J14", lambda m: m["S1"]["ansambl"].__setitem__("vyhod.max_bar", [5, 10]), ["S1"]),
        ("J14", lambda m: m["S2"]["ansambl"].__setitem__("vhod.porog", [1.5, 2.0, 2.5]), ["S2"]),
        ("J14", lambda m: m["S1"]["vyhod"].__setitem__("max_bar", 5), ["S1"]),
        ("J15", lambda m: m["S1"].__setitem__("trend", {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False}), ["S1"]),
        ("J15", lambda m: m["S2"]["ansambl"].__delitem__("vhod.porog"), ["S2"]),
        ("J16", lambda m: m["S1"]["otbor"].__setitem__("n_sil", 5), ["S1"]),
        ("J16", lambda m: m["S2"]["otbor"].__setitem__("sila", "z"), ["S2"]),
        ("J17", lambda m: m["S2"].__delitem__("otbor"), ["S2"]),
        ("J18", lambda m: m["S1"]["vhod"].__setitem__("porog", 2.0), ["S1"]),
        ("J19", lambda m: m["S1"]["vhod"].__setitem__("beta_okno", 125), ["S1"]),
        ("J19", lambda m: m["S2"]["vhod"].__setitem__("baza", "otnositelno_indeksa"), ["S2"]),
        ("J19", lambda m: m["S2"].__delitem__("rynok"), ["S2"]),
        ("J20", lambda m: m["S1"]["vyhod"].__setitem__("max_bar", 5), ["S1"]),
        ("J21", lambda m: m["S1"]["dop"]["cena_z"].__setitem__("okno", 10), ["S1"]),
        ("J21", lambda m: m["S2"]["dop"]["cena_z"].__setitem__("porog", 1.5), ["S2"]),
        ("J21", lambda m: m["S2"].__delitem__("dop"), ["S2"]),
        ("J22", lambda m: m["S1"]["dop"].__setitem__("rezhim_vol_max", 1.2), ["S1"]),
        ("J22", lambda m: m["S2"].__setitem__("dop", {"rezhim_vol_min": 1.0}), ["S2"]),
        ("J23", lambda m: m["S1"].__setitem__("dop", {"rezhim_vol_max": 1.0}), ["S1"]),
        ("J24", lambda m: m["S1"]["vyhod"].__setitem__("srednyaya", {"tip": "z", "z": 0.5}), ["S1"]),
        ("J24", lambda m: m["S2"]["vyhod"].__setitem__("srednyaya", {"tip": "peresechenie"}), ["S2"]),
        ("J24", lambda m: m["S2"]["vyhod"].__setitem__("max_bar", 10), ["S2"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    assert sverit("J01", zag("J02"), rows) != []                                       # карточка другого варианта
