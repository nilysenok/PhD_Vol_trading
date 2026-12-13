"""R14, раздел 2.5 главы 2: у HAR-J h1 и h5 вместо ступеней UPR8 — актуальные версии UPR11 (h1 `R9`, h5 `S1`; C1 — отдельной строкой «минимальная, коэффициенты фиксированы»); числа из решений клеток.
Таблица `TAB/CH2/2_5_modeli.csv` (генератор t2tab): версия роли «extra:минимальная…» входит отдельной строкой. Мутанты — на тексте в памяти, диск не меняется."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
G = ROOT / "docs/otchety/gl3v"
sys.path.insert(0, str(G / "GL2/scripts"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import build  # noqa: E402
import upr_check  # noqa: E402

from models_v2.gl3v.t2tab import t_feat  # noqa: E402

DOC = (G / "GL2/CH2_MODELI_R12.md").read_text(encoding="utf-8")


def sec25(doc: str = DOC) -> list:
    i = doc.index("## 2.5.")
    return doc[i:doc.index("\n## ", i + 3)].splitlines()


def harj(rows: list, h: int) -> list:
    return [ln for ln in rows if ln.startswith(f"| HAR-J | h = {h} |")]


def test_harj_h1_h5_rows_are_upr11_versions_not_upr8():
    rows = sec25()
    r1, r5 = harj(rows, 1), harj(rows, 5)
    assert len(r1) == 1 and "`UPR11.HJ1.R9`" in r1[0] and "оценены один раз" in r1[0]
    assert len(r5) == 2 and "`UPR11.HJ5.S1`" in r5[0] and "переоценка раз в 2 года" in r5[0]
    assert "`UPR11.HJ5.C1`" in r5[1] and "минимальная, коэффициенты фиксированы" in r5[1]
    assert not any("дальнейшее упрощение не принято" in ln for ln in r1 + r5)


def test_numbers_equal_decisions_and_checker_green():
    d1, d5 = (json.loads((G / f"UPR11/decisions_HJ{k}.json").read_text(encoding="utf-8")) for k in (1, 5))
    rows = sec25()
    for ln, d, sid in ((harj(rows, 1)[0], d1, "UPR11.HJ1.R9"), (harj(rows, 5)[0], d5, "UPR11.HJ5.S1"), (harj(rows, 5)[1], d5, "UPR11.HJ5.C1")):
        c = [x.strip() for x in ln.strip("|").split("|")]
        s = next(x for x in d["steps"] if x["id"] == sid)
        assert c[6] == f"{d['base']['cx']['params']} → {s['cx']['params']}"
        assert c[7] == f"{s['vs_base']['loss_pct']:.2f}".replace(".", ",")
        assert c[8] == f"{s['vs_base']['upper90_pct']:.2f}".replace(".", ",")
    assert upr_check.check(DOC)[1] == []


@pytest.mark.parametrize("what", ["s1_loss", "no_c1_row", "s1_replaced_by_c1", "old_upr8_row"])
def test_mutations_in_section_25_are_caught(what):
    s1, c1 = harj(sec25(), 5)
    if what == "s1_loss":
        doc = DOC.replace(s1, s1.replace("| 1,54 |", "| 1,45 |"))
    elif what == "no_c1_row":
        doc = DOC.replace(c1 + "\n", "")
    elif what == "s1_replaced_by_c1":
        doc = DOC.replace("`UPR11.HJ5.S1`: переоценка раз в 2 года", "`UPR11.HJ5.C1`: переоценка раз в 2 года")
    else:
        doc = DOC.replace(s1 + "\n", "| HAR-J | h = 5 | дальнейшее упрощение не принято | — | — | — | — | — | — | база упрощения |\n")
    assert doc != DOC and upr_check.check(doc)[1]


def _v(sid: str, role: str, rec: bool, n: int) -> dict:
    return {"model": "HAR-J", "series_id": sid, "role": role, "recommended": rec, "n_inputs": float(n), "m17_full_cal": 0.6, "kl": "KL0"}


def test_t2tab_25_has_minimal_row_separately(monkeypatch):
    fx = {"1": {"versions": []}, "22": {"versions": []},
          "5": {"versions": [_v("T1c10.E1", "exact", False, 20), _v("UPR11.HJ5.S1", "simple", True, 5),
                             _v("UPR11.HJ5.C1", "extra:минимальная, коэффициенты фиксированы", False, 3),
                             _v("T1S7.h5.Z.E2P6", "extra:прежняя простая (вытеснена UPR11.HJ5.S1 по (141))", False, 9)]}}
    rows = [r for r in t_feat.t25_models(fx, [], 234) if r["model"] == "HAR-J" and r["h"] == 5]
    assert [(r["series_id"], r["role"], r["recommended"]) for r in rows] == [
        ("T1c10.E1", "exact", "нет"), ("UPR11.HJ5.S1", "simple", "да"), ("UPR11.HJ5.C1", "минимальная, коэффициенты фиксированы", "нет")]
    monkeypatch.setattr(t_feat, "MIN_ROLE", "extra:нет такой")  # мутант: строка C1 выпала
    assert len([r for r in t_feat.t25_models(fx, [], 234) if r["h"] == 5 and r["model"] == "HAR-J"]) == 2


def test_build_declares_chosen_and_extra_versions():
    assert build.CHOSEN == {("HAR-J", 1): "UPR11.HJ1.R9", ("HAR-J", 5): "UPR11.HJ5.S1"}
    assert [e[3] for e in build.EXTRA] == ["UPR11.HJ5.C1"]
