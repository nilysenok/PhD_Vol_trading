"""K29, круг 19, G9: карточки `varianty/W01.json … W04.json` и `KARTOCHKA_19.json` равны карточке `KARTOCHKA_19.md` (таблица «Варианты», список 43 вариантов W02 по семействам,
представители): члены, стратегии, веса, порядок; у W02 — 43 члена, сумма весов каждого из пяти семейств равна 1; W03 = W01 + S1 варианта T03 (в S2 его нет); все четыре читаются
загрузчиком сборки; толкования Р218… записаны. Ожидание строится из текста карточки, не из JSON. Счёта нет. Мутанты: подмена веса, члена, стратегии, потеря и лишний член, T03 в S2,
семейство, ключи карточки круга — ловятся."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import sborka_zagruzka as sz

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_19.md"
VAR = DOC / "varianty"
IDS = ["W01", "W02", "W03", "W04"]
SEMEJSTVA_W = {"W01": "sborka_5", "W02": "sborka_43", "W03": "sborka_5_razryv", "W04": "sborka_2"}
KLYUCHI = {"id", "opisanie", "semejstvo", "ogovorka", "sborka"}
KARTA_KRUGA = {"karta": 19, "varianty": IDS, "popytka_nachalo": 721, "opredelenie": "s_dividendami", "shkala": "kalendarnaya"}


def tekst():
    return KARTA.read_text(encoding="utf-8")


def stroki_tablicy():
    """{id: [ячейки]} таблицы раздела «Варианты» карточки."""
    r = {}
    for ln in tekst().split("\n"):
        m = re.match(r"^\| (W0\d) \|", ln)
        if m:
            r[m[1]] = [c.strip() for c in ln.strip().strip("|").split("|")]
    return r


def semejstva_43():
    """[(семейство, [id])] из строки «Список 43 вариантов W02 (по семействам): …»."""
    ln = next(x for x in tekst().split("\n") if x.startswith("Список 43 вариантов W02"))
    tela = ln.split("(по семействам):")[1].strip().rstrip(".")
    out = []
    for chast in tela.split(";"):
        imya, ids = chast.split("—")
        out.append((imya.strip(), re.findall(r"[A-Z]\d\d", ids)))
    return out


def predstaviteli():
    ln = next(x for x in tekst().split("\n") if x.startswith("**Правило выбора представителя**"))
    return re.findall(r"\*\*([A-Z]\d\d)\*\*", ln.split("Представители:")[1])


def chleny(ids, strategiya, ves=lambda i: 1.0):
    return [{"variant": i, "strategiya": strategiya, "ves": ves(i)} for i in ids]


def ozhidanie():
    """{id: {"S1": [...], "S2": [...]}} — из текста карточки."""
    tb, sem, pr = stroki_tablicy(), semejstva_43(), predstaviteli()
    assert sorted(tb) == IDS and len(pr) == 5 and [len(i) for _, i in sem] == [17, 22, 2, 1, 1]
    w01 = re.findall(r"[A-Z]\d\d", tb["W01"][1].split("—")[0])
    assert w01 == pr and "стратегии S1" in tb["W01"][1] and "S2" in tb["W01"][2] and tb["W01"][1].endswith("вес 1")
    w04 = re.findall(r"[A-Z]\d\d", tb["W04"][1].split("—")[0])
    assert tb["W03"][1].startswith("как W01") and "T03" in tb["W03"][1] and tb["W03"][2].startswith("как W01 (пять членов)")
    assert "1 / (число вариантов семейства)" in tb["W02"][1] and tb["W02"][2].startswith("то же")
    chislo = {i: len(ids) for _, ids in sem for i in ids}
    vse = [i for _, ids in sem for i in ids]
    assert len(vse) == 43 and len(set(vse)) == 43
    return {
        "W01": {s: chleny(w01, s) for s in ("S1", "S2")},
        "W02": {s: chleny(vse, s, lambda i: 1 / next(len(ids) for _, ids in sem if i in ids)) for s in ("S1", "S2")},
        "W03": {"S1": chleny(w01 + ["T03"], "S1"), "S2": chleny(w01, "S2")},
        "W04": {s: chleny(w04, s) for s in ("S1", "S2")},
    }, chislo


def sverit(d, vid, ozh):
    """Список расхождений карточки-словаря d с ожиданием; пусто — равны."""
    r = []
    if set(d) != KLYUCHI or d.get("id") != vid or d.get("semejstvo") != SEMEJSTVA_W[vid]:
        r.append("ключи / id / семейство")
    sb = d.get("sborka", {})
    for s in ("S1", "S2"):
        got, want = sb.get(s, []), ozh[vid][s]
        if len(got) != len(want) or any(set(g) != {"variant", "strategiya", "ves"} or g["variant"] != w["variant"] or g["strategiya"] != w["strategiya"]
                                         or abs(g["ves"] - w["ves"]) > 1e-15 for g, w in zip(got, want)):
            r.append(f"{s}: члены")
    return r


@pytest.mark.parametrize("vid", IDS)
def test_karta_varianta_ravna_kartochke(vid):
    ozh, _ = ozhidanie()
    d = json.loads((VAR / f"{vid}.json").read_text(encoding="utf-8"))
    assert sverit(d, vid, ozh) == []


def test_w02_sorok_tri_chlena_vesa_semejstv_ravny_odnomu():
    ozh, chislo = ozhidanie()
    sem = {i: n for n, ids in semejstva_43() for i in ids}
    for s in ("S1", "S2"):
        d = json.loads((VAR / "W02.json").read_text(encoding="utf-8"))["sborka"][s]
        assert len(d) == 43 and len({c["variant"] for c in d}) == 43 and {c["strategiya"] for c in d} == {s}
        summy = {}
        for c in d:
            summy[sem[c["variant"]]] = summy.get(sem[c["variant"]], 0.0) + c["ves"]
            assert c["ves"] == pytest.approx(1 / chislo[c["variant"]], abs=1e-15)
        assert sorted(summy) == sorted(n for n, _ in semejstva_43()) and all(v == pytest.approx(1.0, abs=1e-12) for v in summy.values())
        assert sum(summy.values()) == pytest.approx(5.0, abs=1e-12)


def test_w03_dobavlyaet_T03_tolko_v_S1_a_w01_i_w04_bez_nego():
    j = {i: json.loads((VAR / f"{i}.json").read_text(encoding="utf-8"))["sborka"] for i in IDS}
    assert [c["variant"] for c in j["W03"]["S1"]] == [c["variant"] for c in j["W01"]["S1"]] + ["T03"]
    assert [c["variant"] for c in j["W03"]["S2"]] == [c["variant"] for c in j["W01"]["S2"]]
    assert all("T03" not in [c["variant"] for c in x[s]] for i, x in j.items() if i != "W03" for s in ("S1", "S2"))
    assert [c["variant"] for c in j["W04"]["S1"]] == ["E02", "M12"]


def test_kartochka_kruga_19_json():
    assert json.loads((VAR / "KARTOCHKA_19.json").read_text(encoding="utf-8")) == KARTA_KRUGA
    assert list(json.loads((VAR / "KARTOCHKA_19.json").read_text(encoding="utf-8"))) == list(KARTA_KRUGA)


def test_vse_chetyre_sborki_chitayutsya_zagruzchikom_i_chleny_sushchestvuyut():
    ozh, _ = ozhidanie()
    for vid in IDS:
        sb = sz.zagruzit(VAR / f"{vid}.json")
        assert isinstance(sb, sz.Sborka) and sb.id == vid and len(sz.hesh(sb)) == 64
        for s in ("S1", "S2"):
            assert [(c.variant.id, c.strategiya) for c in getattr(sb, s)] == [(w["variant"], w["strategiya"]) for w in ozh[vid][s]]
            assert all(c.variant.dividendy in (True, False) for c in getattr(sb, s))
    assert len({sz.hesh(sz.zagruzit(VAR / f"{v}.json")) for v in IDS}) == 4


def test_chleny_proshli_razrabotku_nahodyatsya_v_tablicah_krugov():
    ozh, _ = ozhidanie()
    vse = set()
    for p in DOC.glob("KRUG_[0-9]*.csv"):
        if re.fullmatch(r"KRUG_\d+\.csv", p.name):
            vse |= set(l.split(",")[0] for l in p.read_text(encoding="utf-8").splitlines()[1:])
    nuzhnye = {w["variant"] for x in ozh["W02"].values() for w in x} | {"T03"}
    assert nuzhnye <= vse


def test_tolkovaniya_zapisany():
    t = (DOC / "KRUG_19_opredeleniya.md").read_text(encoding="utf-8")
    assert "Р218" in t and all(i in t for i in IDS) and "KARTOCHKA_19.md" in t and "Дополнение K29" in t
    nomera = [int(x) for x in re.findall(r"^Р(\d+)\.", t, re.M)]
    assert nomera and nomera[0] == 218 and nomera == list(range(218, 218 + len(nomera)))


MUTANTY = {
    "ves": lambda d: d["sborka"]["S1"][0].__setitem__("ves", d["sborka"]["S1"][0]["ves"] * 1.01),
    "chlen": lambda d: d["sborka"]["S1"][0].__setitem__("variant", "G19"),
    "strategiya": lambda d: d["sborka"]["S2"][0].__setitem__("strategiya", "S1"),
    "poterya_chlena": lambda d: d["sborka"]["S2"].pop(),
    "lishnij_chlen": lambda d: d["sborka"]["S1"].append({"variant": "H02", "strategiya": "S1", "ves": 1.0}),
    "T03_v_S2": lambda d: d["sborka"]["S2"].append({"variant": "T03", "strategiya": "S2", "ves": 1.0}),
    "semejstvo": lambda d: d.__setitem__("semejstvo", "sborka"),
    "lishnij_klyuch": lambda d: d.__setitem__("S1", {}),
    "poryadok": lambda d: d["sborka"]["S1"].reverse(),
}


@pytest.mark.parametrize("imya", sorted(MUTANTY))
@pytest.mark.parametrize("vid", IDS)
def test_mutant_kartochki_pojman(imya, vid):
    ozh, _ = ozhidanie()
    d = json.loads((VAR / f"{vid}.json").read_text(encoding="utf-8"))
    assert sverit(d, vid, ozh) == []
    m = copy.deepcopy(d)
    MUTANTY[imya](m)
    assert sverit(m, vid, ozh) != [], f"{imya} на {vid} не пойман"
