"""K15-46, круг 46: 9 карточек-сборок `varianty/AX01.json … AX09.json` равны таблицам `KARTOCHKA_46.md`; все читаются загрузчиком сборки
(K29, K61, K61b: ключ члена `ispolnenie`; J22 с `otkrytie_t1` рядом с AR01 `otkrytie_t1`).
Ожидание строится из текста карточки (разбор трёх таблиц: k, доля J22, доля I06), не из JSON. Счёта нет: только загрузчики и хэши.
Мутанты: подмена члена, веса, исполнения, стратегии, семейства, состава S2 — ловятся."""
import copy
import json
import re
from pathlib import Path

import pytest

from moex_volatility.kontr.pravila import sborka_zagruzka as sz

DOC = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
KARTA = DOC / "KARTOCHKA_46.md"
TOLK = DOC / "KRUG_46_opredeleniya.md"
VAR = DOC / "varianty"
IDS = [f"AX{i:02d}" for i in range(1, 10)]
SEM = ["sborka_j22_vesa"] * 3 + ["sborka_j22_sled"] * 3 + ["sborka_j22_i06"] * 3
SLUZH = {"id", "opisanie", "semejstvo", "ogovorka", "sborka"}


def kletki(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def chislo(s):
    return float(s.replace(",", "."))


def tablicy():
    """{id: {'S1': [(id, ves, ispolnenie)], 'S2': [...]}} — из таблиц карточки (S1 = S2)."""
    t = KARTA.read_text(encoding="utf-8")
    a = t.split("### Баланс весов")[1].split("### Вход J22 на следующий день")[0]
    b = t.split("### Вход J22 на следующий день")[1].split("### J22 вместе с I06")[0]
    c = t.split("### J22 вместе с I06")[1].split("\nФайлы —")[0]
    r = {}
    for blk, n, isp in ((a, 3, "zakrytie_t"), (b, 3, "otkrytie_t1"), (c, 4, "zakrytie_t")):
        for ln in blk.split("\n"):
            if re.match(r"^\| AX\d\d \|", ln):
                k = kletki(ln)
                assert len(k) == n, k
                chl = [("AR01", chislo(k[1]), "otkrytie_t1"), ("J22", chislo(k[2]), isp)]
                if n == 4:
                    chl.append(("I06", chislo(k[3]), "zakrytie_t"))
                r[k[0]] = {"S1": chl, "S2": list(chl)}
    return r


def zag(hid):
    return json.loads((VAR / f"{hid}.json").read_text(encoding="utf-8"))


def spisok(chl, sid):
    return [{"variant": g, "strategiya": sid, "ves": w, "ispolnenie": e} for g, w, e in chl]


def sverit(hid, j, rows):
    """Список расхождений карточки j с ожиданием из таблицы. Пусто — равна."""
    bad = []
    if j.get("id") != hid:
        bad.append("id")
    if j.get("semejstvo") != SEM[IDS.index(hid)]:
        bad.append("semejstvo")
    if not isinstance(j.get("ogovorka"), str) or "KARTOCHKA_46" not in j["ogovorka"]:
        bad.append("ogovorka")
    op = j.get("opisanie", "")
    if hid not in op or SEM[IDS.index(hid)] not in op or "KARTOCHKA_46" not in op:
        bad.append("opisanie")
    if set(j) != SLUZH:
        bad.append("lishnee")
    if set(j.get("sborka", {})) != {"S1", "S2"}:
        bad.append("sborka")
    for sid in ("S1", "S2"):
        if j.get("sborka", {}).get(sid) != spisok(rows[hid][sid], sid):
            bad.append(sid)
    return bad


def pozdnie_varianty():
    return {h for f in VAR.glob("KARTOCHKA_*.json") if int(f.stem.split("_")[1]) > 46
            for h in json.loads(f.read_text(encoding="utf-8"))["varianty"]}


def test_tablicy_9_strok_i_vesa():
    rows = tablicy()
    assert sorted(rows) == IDS
    t = KARTA.read_text(encoding="utf-8")
    assert "Попытки № 1293–1310 (9 вариантов × 2 столбца" in t and '"bez_luchshih_dnej": 3' in t and "`popytka_nachalo` 1293" in t
    assert rows["AX01"]["S1"] == [("AR01", 0.955, "otkrytie_t1"), ("J22", 0.45, "zakrytie_t")]
    assert rows["AX04"]["S2"] == [("AR01", 1.0, "otkrytie_t1"), ("J22", 0.25, "otkrytie_t1")]
    assert rows["AX09"]["S1"] == [("AR01", 0.91, "otkrytie_t1"), ("J22", 0.35, "zakrytie_t"), ("I06", 0.2, "zakrytie_t")]
    assert [len(rows[h]["S1"]) for h in IDS] == [2] * 6 + [3] * 3


@pytest.mark.parametrize("hid", IDS)
def test_ax_ravny_tablice_karty(hid):
    assert sverit(hid, zag(hid), tablicy()) == [], hid


def test_ispolnenie_j22_tolko_u_ax04_ax06():
    for h in IDS:
        for sid in ("S1", "S2"):
            ispj = [e["ispolnenie"] for e in zag(h)["sborka"][sid] if e["variant"] == "J22"]
            assert ispj == [("otkrytie_t1" if h in IDS[3:6] else "zakrytie_t")], h


@pytest.mark.parametrize("hid", IDS)
def test_zagruzchik_sborki_chitaet(hid):
    """Сборка из 2 и 3 членов; J22 `otkrytie_t1` рядом с AR01 `otkrytie_t1` читается; S1 = S2; члены существуют."""
    rows = tablicy()[hid]
    sb = sz.zagruzit(VAR / f"{hid}.json")
    assert isinstance(sb, sz.Sborka) and sb.id == hid and len(sz.hesh(sb)) == 64
    for sid in ("S1", "S2"):
        chl = getattr(sb, sid)
        assert [(c.variant.id, c.strategiya, c.ves, c.ispolnenie) for c in chl] == [(g, sid, w, e) for g, w, e in rows[sid]]
        for g, _, _ in rows[sid]:
            assert (VAR / f"{g}.json").exists()
    assert len(sb.S1) == len(sb.S2) == (3 if hid in IDS[6:] else 2)


def test_heshi_9_razlichny_i_otlichny_ot_baz():
    h = {g: sz.hesh(sz.zagruzit(VAR / f"{g}.json")) for g in IDS}
    assert len(set(h.values())) == 9, sorted(h.items())
    hj = {g: sz.hesh_json(VAR / f"{g}.json") for g in IDS}
    assert len(set(hj.values())) == 9
    for baza in ("AR01", "AV07", "AW01", "AW02", "J22", "I06"):
        assert sz.hesh(sz.zagruzit(VAR / f"{baza}.json")) not in h.values()


def test_spisok_i_klyuchi_kartochki_kruga_46():
    k = json.loads((VAR / "KARTOCHKA_46.json").read_text(encoding="utf-8"))
    assert k == {"karta": 46, "varianty": IDS, "popytka_nachalo": 1293, "opredelenie": "s_dividendami", "shkala": "kalendarnaya",
                 "bez_luchshih_dnej": 3}
    assert sorted(p.stem for p in VAR.glob("AX[0-9][0-9].json")) == IDS
    assert not (set(IDS) & pozdnie_varianty())


def test_tolkovaniya_zapisany():
    t = TOLK.read_text(encoding="utf-8")
    nomera = [int(m) for m in re.findall(r"^Р(\d+)\. ", t, re.M)]
    assert nomera == list(range(455, 455 + len(nomera))) and len(nomera) >= 5
    for tema in ("sborka", "ispolnenie", "otkrytie_t1", "zakrytie_t", "AR01", "I06", "J22", "AV07", "`sborka_j22_vesa`", "`sborka_j22_sled`",
                 "`sborka_j22_i06`", "Р1–Р454", "1293", "K61b", "bez_luchshih_dnej", "≥ 2022 не читались", "следующий бар", "kand.py"):
        assert tema in t, tema


def test_myutanty_kartochek_pojmany():
    rows = tablicy()
    top = lambda k, v: (lambda m: m.__setitem__(k, v))
    sb = lambda sid, n, k, v: (lambda m: m["sborka"][sid][n].__setitem__(k, v))
    cases = [
        ("AX01", sb("S1", 1, "variant", "I06"), ["S1"]), ("AX01", sb("S2", 1, "ves", 0.5), ["S2"]), ("AX02", sb("S1", 0, "ves", 0.955), ["S1"]),
        ("AX03", sb("S2", 1, "ves", 0.45), ["S2"]), ("AX04", sb("S1", 1, "ispolnenie", "zakrytie_t"), ["S1"]),
        ("AX05", sb("S2", 1, "ispolnenie", "zakrytie_t"), ["S2"]), ("AX06", lambda m: m["sborka"]["S1"][1].pop("ispolnenie"), ["S1"]),
        ("AX02", sb("S1", 1, "ispolnenie", "otkrytie_t1"), ["S1"]), ("AX01", sb("S1", 0, "ispolnenie", "zakrytie_t"), ["S1"]),
        ("AX07", sb("S1", 2, "ves", 0.1), ["S1"]), ("AX08", lambda m: m["sborka"]["S2"].pop(), ["S2"]),
        ("AX09", lambda m: m["sborka"]["S1"].reverse(), ["S1"]), ("AX09", sb("S1", 2, "strategiya", "S2"), ["S1"]),
        ("AX07", lambda m: m["sborka"]["S2"].append({"variant": "I09", "strategiya": "S2", "ves": 0.1, "ispolnenie": "zakrytie_t"}), ["S2"]),
        ("AX01", top("semejstvo", "sborka_j22_sled"), ["semejstvo"]), ("AX07", top("semejstvo", "sborka_j22_vesa"), ["semejstvo"]),
        ("AX01", top("id", "AX02"), ["id"]), ("AX01", top("lishnee", 1), ["lishnee"]), ("AX01", top("dividendy", True), ["lishnee"]),
        ("AX03", top("ogovorka", "x"), ["ogovorka"]),
    ]
    for hid, mut, want in cases:
        m = copy.deepcopy(zag(hid))
        assert sverit(hid, m, rows) == []
        mut(m)
        assert sverit(hid, m, rows) == want, (hid, want)
    for a, b in (("AX01", "AX02"), ("AX01", "AX05"), ("AX02", "AX06"), ("AX07", "AX08"), ("AX08", "AX09"), ("AX01", "AX07")):
        assert sverit(a, zag(b), rows) != []
