"""K15-52 + K63, круг 52: члены BD01–BD04 = AR01 с одним полем блока `razryv_otkr` (`stop` 1,0 / 2,0, `cel` 0,4 / 0,6); сборки BD05–BD12 = таблица `KARTOCHKA_52.md`; загрузчик читает все двенадцать.
Запрет стопа с `ili`, `porog_storon`, `zapret_korotkih` (Р492) снят листом K63 (`DVIZHOK.md`, «Дополнение K63»): BD01, BD02, BD05–BD08 сделаны.
Ожидание строится из текста карточки, не из JSON. Счёта нет. Мутанты: подмена поля члена, веса, исполнения, состава, стратегии члена, семейства."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import sborka_zagruzka as sz

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_52.md"
TOLK = DOC / "KRUG_52_opredeleniya.md"
VAR = DOC / "varianty"
CHLENY = ["BD01", "BD02", "BD03", "BD04"]
SBORKI = ["BD05", "BD06", "BD07", "BD08", "BD09", "BD10", "BD11", "BD12"]
VSE = CHLENY + SBORKI
SLUZH = {"id", "opisanie", "semejstvo", "ogovorka", "sborka"}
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


def pole_chlena(hid):
    """(поле блока `razryv_otkr`, значение) члена BD01–BD04 — из таблицы карточки."""
    m = re.search(r"`razryv_otkr\.(\w+)` ([\d,]+)", strok_tablicy(hid)[1])
    return m.group(1), chislo(m.group(2))


def cel_chlena(hid):
    pole, x = pole_chlena(hid)
    assert pole == "cel"
    return x


def sostav(hid, sid):
    """(семейство, [(вариант, стратегия, вес, исполнение)]) стратегии sid — из строки таблицы карточки."""
    k = strok_tablicy(hid)
    sem, razryv, forma = k[1].strip("`"), k[2], k[3]
    if hid in ("BD05", "BD06", "BD07", "BD08"):
        chl = [(razryv, sid, 1.0)]
    elif hid in ("BD09", "BD10"):
        chast = razryv.split(";")[0 if sid == "S1" else 1]
        chl = [(g, st, chislo(v)) for v, g, st in re.findall(r"([\d,]+) · (\w+):(S\d)", chast)]
        forma = "А" if sid == "S1" else "Б"
    else:
        chl = [(g, sid, TRETX) for g in ("AR01", "BD03", "BD04")]
    chl = [(g, st, v, "otkrytie_t1") for g, st, v in chl]
    if forma.startswith("А"):
        chl += [("J22", sid, 0.2, "zakrytie_t"), ("AY06", sid, 0.7, "zakrytie_t")]
    else:
        chl += [("AY06", sid, 1.4, "zakrytie_t")]
    return sem, chl


def zag(hid):
    return json.loads((VAR / f"{hid}.json").read_text(encoding="utf-8"))


def ozhidaemyj_chlen(hid):
    j = copy.deepcopy(zag("AR01"))
    j["id"] = hid
    pole, x = pole_chlena(hid)
    for s in ("S1", "S2"):
        j[s]["razryv_otkr"][pole] = x
    return j


def sverit_chlen(hid, j):
    ozhid = ozhidaemyj_chlen(hid)
    bad = [k for k in ("S1", "S2", "dividendy", "den", "semejstvo") if j.get(k) != ozhid[k]]
    if j.get("id") != hid:
        bad.append("id")
    if "KARTOCHKA_52" not in j.get("opisanie", "") or hid not in j.get("opisanie", ""):
        bad.append("opisanie")
    if set(j) != set(ozhid):
        bad.append("lishnee")
    return bad


def sverit_sborku(hid, j):
    bad = []
    if j.get("id") != hid:
        bad.append("id")
    if j.get("semejstvo") != sostav(hid, "S1")[0]:
        bad.append("semejstvo")
    if "KARTOCHKA_52" not in j.get("opisanie", "") or hid not in j.get("opisanie", ""):
        bad.append("opisanie")
    if set(j) != SLUZH:
        bad.append("lishnee")
    for sid in ("S1", "S2"):
        ozhid = [{"variant": g, "strategiya": st, "ves": w, "ispolnenie": e} for g, st, w, e in sostav(hid, sid)[1]]
        if j.get("sborka", {}).get(sid) != ozhid:
            bad.append(sid)
    return bad


def test_tablica_karty():
    assert cel_chlena("BD03") == 0.4 and cel_chlena("BD04") == 0.6
    assert "`razryv_otkr.stop` 1,0" in strok_tablicy("BD01")[1] and "`razryv_otkr.stop` 2,0" in strok_tablicy("BD02")[1]
    assert sostav("BD09", "S1")[1][:2] == [("AR01", "S1", 0.75, "otkrytie_t1"), ("AR01", "S2", 0.25, "otkrytie_t1")]
    assert sostav("BD09", "S2")[1] == [("AR01", "S2", 0.75, "otkrytie_t1"), ("AR01", "S1", 0.25, "otkrytie_t1"), ("AY06", "S2", 1.4, "zakrytie_t")]
    assert sostav("BD10", "S2")[1][:2] == [("AR01", "S2", 0.5, "otkrytie_t1"), ("AR01", "S1", 0.5, "otkrytie_t1")]
    assert [g for g, *_ in sostav("BD11", "S1")[1]] == ["AR01", "BD03", "BD04", "J22", "AY06"]
    assert [g for g, *_ in sostav("BD12", "S2")[1]] == ["AR01", "BD03", "BD04", "AY06"]
    assert sostav("BD11", "S1")[0] == sostav("BD12", "S1")[0] == "sborka_cel" and sostav("BD09", "S1")[0] == "sborka_perekrestnaya"
    t = tekst_karty()
    assert "Попытки № 1411–1434 (12 вариантов × 2 столбца)" in t and '"bez_luchshih_dnej": 3' in t and "`popytka_nachalo` 1411" in t


@pytest.mark.parametrize("hid", CHLENY)
def test_chlen_raven_obrazcu_plyus_pole(hid):
    assert sverit_chlen(hid, zag(hid)) == []
    o, j = zag("AR01"), zag(hid)
    pole, x = pole_chlena(hid)
    for s in ("S1", "S2"):
        a, b = copy.deepcopy(j[s]), copy.deepcopy(o[s])
        assert a != b, (hid, s)
        assert a["razryv_otkr"].pop(pole) == x and b["razryv_otkr"].pop(pole) == {"cel": 0.5, "stop": None}[pole]
        assert a == b, (hid, s)
    assert j["S1"]["razryv_otkr"]["ili"] == o["S1"]["razryv_otkr"]["ili"]


def test_stop_chleny_zagruzhayutsya_posle_k63():
    """Р492 снят листом K63: AR01 со `stop` загружается (у S1 есть `ili`); значения 1,0 и 2,0 — из таблицы карточки; `stop` с `podtverzhdenie` по-прежнему ошибка."""
    from moex_volatility.kontr.pravila import variant as vr
    for hid in ("BD01", "BD02"):
        v = vr.zagruzit(VAR / f"{hid}.json")
        x = pole_chlena(hid)[1]
        assert v.S1.razryv_otkr.stop == x == v.S2.razryv_otkr.stop and v.S1.razryv_otkr.ili is not None and v.S1.razryv_otkr.porog_storon is not None
    j = copy.deepcopy(zag("BD01"))
    j["S1"]["razryv_otkr"]["podtverzhdenie"] = True
    with pytest.raises(vr.VariantOshibka):
        vr.iz_slovarya(j)


@pytest.mark.parametrize("hid", SBORKI)
def test_sborka_ravna_tablice(hid):
    assert sverit_sborku(hid, zag(hid)) == [], hid


def test_ves_tretx_polnaya_tochnost():
    for hid in ("BD11", "BD12"):
        for sid in ("S1", "S2"):
            ves = [c["ves"] for c in zag(hid)["sborka"][sid][:3]]
            assert ves == [1 / 3] * 3 and sum(ves) == pytest.approx(1.0, abs=1e-15)


@pytest.mark.parametrize("hid", ["BD09", "BD10"])
def test_perekrestnaya_chuzhaya_strategiya(hid):
    sb = zag(hid)["sborka"]
    assert [(c["variant"], c["strategiya"]) for c in sb["S1"][:2]] == [("AR01", "S1"), ("AR01", "S2")]
    assert [(c["variant"], c["strategiya"]) for c in sb["S2"][:2]] == [("AR01", "S2"), ("AR01", "S1")]
    assert sum(c["ves"] for c in sb["S1"][:2]) == pytest.approx(1.0) == sum(c["ves"] for c in sb["S2"][:2])


@pytest.mark.parametrize("hid", SBORKI)
def test_zagruzchik_chitaet_sborku(hid):
    sb = sz.zagruzit(VAR / f"{hid}.json")
    assert isinstance(sb, sz.Sborka) and sb.id == hid and len(sz.hesh(sb)) == 64
    for sid in ("S1", "S2"):
        ozhid = [(g, st, w, e) for g, st, w, e in sostav(hid, sid)[1]]
        assert [(c.variant.id, c.strategiya, c.ves, c.ispolnenie) for c in getattr(sb, sid)] == ozhid
        for g, *_ in ozhid:
            assert (VAR / f"{g}.json").exists()


@pytest.mark.parametrize("hid", CHLENY)
def test_zagruzchik_chitaet_chlen(hid):
    from moex_volatility.kontr.pravila import variant as vr
    assert vr.zagruzit(VAR / f"{hid}.json").id == hid


def test_heshi_razlichny():
    h = {g: sz.hesh(sz.zagruzit(VAR / f"{g}.json")) for g in SBORKI}
    assert len(set(h.values())) == 8, sorted(h.items())
    hj = {g: sz.hesh_json(VAR / f"{g}.json") for g in VSE}
    assert len(set(hj.values())) == 12
    for baza in ("AR01", "AY06", "AZ04", "AZ06"):
        assert sz.hesh_json(VAR / f"{baza}.json") not in hj.values()


def test_spisok_karty_dvenadcat():
    spisok = json.loads((VAR / "KARTOCHKA_52.json").read_text(encoding="utf-8"))
    assert spisok == {"karta": 52, "varianty": VSE, "popytka_nachalo": 1411,
                      "opredelenie": "s_dividendami", "shkala": "kalendarnaya", "bez_luchshih_dnej": 3}
    for hid in spisok["varianty"]:
        assert sz.hesh_json(VAR / f"{hid}.json")


def test_tolkovaniya_zapisany():
    t = TOLK.read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(492, 492 + len(nomera))) and len(nomera) >= 5
    for tema in ("`stop`", "`ili`", "`porog_storon`", "`zapret_korotkih`", "BD01, BD02, BD05–BD08", "`razryv_otkr.cel`", "`sborka_cel`",
                 "`sborka_perekrestnaya`", "`AR01:S1`", "0.3333333333333333", "Р1–Р491", "1411", "`maks_signalov`", "«вес после убытка»",
                 "`zakrytie_t`", "`otkrytie_t1`", "≥ 2022 не читались", "9052", "`KARTOCHKA_52.json`", "снято листом K63"):
        assert tema in t, tema


def test_myutanty_pojmany():
    cases_chlen = [
        ("BD03", lambda m: m["S1"]["razryv_otkr"].__setitem__("cel", 0.5), ["S1"]),
        ("BD03", lambda m: m["S2"]["razryv_otkr"].__setitem__("cel", 0.6), ["S2"]),
        ("BD04", lambda m: m["S2"]["razryv_otkr"].__setitem__("cel", 0.4), ["S2"]),
        ("BD04", lambda m: m["S1"]["razryv_otkr"]["ili"].__setitem__("okno", 30), ["S1"]),
        ("BD04", lambda m: m["S1"]["razryv_otkr"].__setitem__("stop", 1.0), ["S1"]),
        ("BD03", lambda m: m.__setitem__("semejstvo", "sborka_cel"), ["semejstvo"]),
        ("BD01", lambda m: m["S1"]["razryv_otkr"].__setitem__("stop", 2.0), ["S1"]),
        ("BD02", lambda m: m["S2"]["razryv_otkr"].__setitem__("stop", 1.0), ["S2"]),
        ("BD02", lambda m: m["S2"]["razryv_otkr"].__setitem__("stop", None), ["S2"]),
        ("BD01", lambda m: m["S2"]["razryv_otkr"].__setitem__("cel", 0.4), ["S2"]),
    ]
    for hid, mut, want in cases_chlen:
        m = copy.deepcopy(zag(hid))
        assert sverit_chlen(hid, m) == []
        mut(m)
        assert sverit_chlen(hid, m) == want, (hid, want)
    sb = lambda sid, n, k, v: (lambda x: x["sborka"][sid][n].__setitem__(k, v))
    top = lambda k, v: (lambda x: x.__setitem__(k, v))
    cases = [
        ("BD09", sb("S1", 0, "ves", 0.5), ["S1"]), ("BD09", sb("S2", 1, "ves", 0.5), ["S2"]),
        ("BD09", sb("S1", 1, "strategiya", "S1"), ["S1"]), ("BD10", sb("S2", 0, "strategiya", "S1"), ["S2"]),
        ("BD10", sb("S1", 3, "ves", 1.4), ["S1"]), ("BD10", lambda x: x["sborka"]["S2"].pop(2), ["S2"]),
        ("BD11", sb("S1", 0, "ves", 0.33), ["S1"]), ("BD11", sb("S2", 2, "ves", 0.5), ["S2"]),
        ("BD11", sb("S1", 1, "ispolnenie", "zakrytie_t"), ["S1"]), ("BD12", sb("S2", 3, "ispolnenie", "otkrytie_t1"), ["S2"]),
        ("BD12", sb("S1", 2, "variant", "BD03"), ["S1"]), ("BD12", lambda x: x["sborka"]["S1"].pop(1), ["S1"]),
        ("BD05", sb("S1", 0, "variant", "BD02"), ["S1"]), ("BD06", sb("S2", 1, "ves", 0.7), ["S2"]), ("BD07", sb("S2", 0, "ispolnenie", "zakrytie_t"), ["S2"]),
        ("BD08", lambda x: x["sborka"]["S1"].pop(0), ["S1"]), ("BD05", sb("S1", 0, "ves", 0.5), ["S1"]), ("BD07", top("semejstvo", "sborka_cel"), ["semejstvo"]),
        ("BD11", top("semejstvo", "sborka_perekrestnaya"), ["semejstvo"]), ("BD09", top("semejstvo", "sborka_cel"), ["semejstvo"]),
        ("BD10", top("id", "BD09"), ["id"]), ("BD12", top("dividendy", True), ["lishnee"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit_sborku(hid, m) == []
        mut(m)
        assert sverit_sborku(hid, m) == want, (hid, want)
