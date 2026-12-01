"""Р7-FX4, (126): роль «точная» строго по (59), (92) п. 1: наименьшая М17 dev среди версий модели, без исключений (обход `PIN` снят).

Читает живой план `fix_h.plan(h)` (сохранённые ряды, обучения нет) и `FIX_R4_SPEC.csv`; мутанты — на синтетике и на копии боевого плана.
"""
from __future__ import annotations

import copy
import csv
from pathlib import Path

import pytest
import test_gl3v_fixt_lib as FL

from models_v2.gl3v.common import fix_h, fix_h_r4 as R4

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/otchety/gl3v"
OLD_PIN = "(92) п. 3"
EXACT_126 = {(5, "HAR-J"): "T1c10.E1", (5, "XGBoost"): "T2S2.D1"}
PREV_EXACT = {(5, "HAR-J"): "T1-FULL-FINAL", (5, "XGBoost"): "T2U.Kv.r2"}
RECOMMENDED = {(5, "HAR-J"): "T1S7.h5.Z.E2P6", (5, "XGBoost"): "T2S5.K2"}  # (126): рекомендованные не меняются


def ver(model, sid, dev, role="exact", rec=False, kl="KL1"):
    return {"model": model, "series_id": sid, "kl": kl, "role": role, "recommended": rec, "numbers": {"m17_dev": dev}, "problems": []}


def old_gate_with_pin(team, h, vs):
    """Мутант: прежний гейт — исключение по метке «(92) п. 3» в решении точной версии (то, что снято в R10)."""
    bl = []
    for m in sorted({v["model"] for v in vs}):
        mine = [v for v in vs if v["model"] == m and (v.get("numbers") or {}).get("m17_dev") is not None]
        exact = [v for v in mine if v["role"] == "exact"]
        if not mine or not exact:
            continue
        best = min(mine, key=lambda v: v["numbers"]["m17_dev"])
        if exact[0]["numbers"]["m17_dev"] > best["numbers"]["m17_dev"] + 1e-12 and OLD_PIN not in (exact[0].get("r4") or {}).get("decision", ""):
            bl.append(f"{team}: {m} h{h}")
    return bl


@pytest.fixture(scope="module")
def plans():
    return {h: fix_h.plan(h) for h in (1, 5, 22)}


def versions(pl):
    return [v for tp in pl["teams"].values() for v in tp["versions"]]


def test_pin_bypass_removed_from_code():
    assert not hasattr(R4, "PIN")
    src = (ROOT / "models_v2/gl3v/common/fix_h_r4.py").read_text(encoding="utf-8")
    assert "PIN not in" not in src


def test_spec_exact_rows_have_no_92_p3_mark():
    rows = list(csv.DictReader(open(DOCS / "FIX/FIX_R4_SPEC.csv", encoding="utf-8", newline="")))
    assert not [r for r in rows if r["role"] == "exact" and OLD_PIN in r["decision"]]


@pytest.mark.parametrize("h", [1, 5, 22])
def test_gate_empty_and_exact_is_minimum_dev_for_every_model(h, plans):
    """Без обхода гейт пуст на всех трёх горизонтах и у всех моделей; точная — ровно одна и с наименьшим М17 dev."""
    pl = plans[h]
    assert not pl["hybrid"]["problems"]
    assert fix_h.blockers(pl) == []
    for team, tp in pl["teams"].items():
        assert R4._most_accurate_gate(team, h, tp["versions"]) == []
        for m in {v["model"] for v in tp["versions"]}:
            mine = [v for v in tp["versions"] if v["model"] == m and v["numbers"].get("m17_dev") is not None]
            ex = [v for v in mine if v["role"] == "exact"]
            assert len(ex) == 1, (h, m)
            assert ex[0]["numbers"]["m17_dev"] <= min(v["numbers"]["m17_dev"] for v in mine) + 1e-12, (h, m, ex[0]["series_id"])


def test_h5_exact_by_126_prior_exact_as_separate_rows_recommended_unchanged(plans):
    vs = versions(plans[5])
    for (h, m), sid in EXACT_126.items():
        ex = [v for v in vs if v["model"] == m and v["role"] == "exact"]
        assert [(v["series_id"], v["kl"]) for v in ex] == [(sid, "KL1")]
        prev = [v for v in vs if v["model"] == m and v["series_id"] == PREV_EXACT[(h, m)]]
        assert len(prev) == 1 and prev[0]["role"].startswith("extra:прежняя точная") and not prev[0]["recommended"] and prev[0]["r4"]["roles"] == []
        rec = [v for v in vs if v["model"] == m and v["recommended"]]
        # ожидание — из архива R11 (класс № 224 г): рекомендованная та же, либо заменена версией UPR8 ((134)) или UPR11 ((138), R13), тогда прежняя рекомендованная осталась строкой без ролей
        old_rec = [v["series_id"] for v in FL.chain(h, 11)["versions"] if v["model"] == m and v["recommended"]]
        assert old_rec == [RECOMMENDED[(h, m)]]
        assert len(rec) == 1
        if rec[0]["series_id"] != old_rec[0]:
            assert rec[0]["series_id"].startswith(("UPR8.", "UPR11.")) and "recommended" in rec[0]["r4"]["roles"]
            kept = [v for v in vs if v["model"] == m and v["series_id"] == old_rec[0]]
            assert len(kept) == 1 and not kept[0]["recommended"] and kept[0]["r4"]["roles"] == []
        assert ex[0]["r4"]["roles"] == ["exact"]  # у модели есть отдельная простая версия — «простейшая» ей не достаётся


def test_prior_exact_remain_exact_where_they_are_minimum(plans):
    """Горизонты 1 и 22 не меняются: HAR-J h1 — FINAL; h22 — J1b, FINAL отдельной строкой; XGBoost h1 — S1, h22 — Kc."""
    got = {(h, v["model"]): v["series_id"] for h in (1, 22) for v in versions(plans[h]) if v["role"] == "exact"}
    # R12 ((126), (135)): точная HAR-J h22 — UPR8.HJ22.N1 (dev меньше, чем у прежней точной J1b); прежняя точная — по архиву R11 — осталась отдельной строкой без ролей
    assert got[(1, "HAR-J")] == "T1-FULL-FINAL" and got[(22, "HAR-J")] == "UPR8.HJ22.N1"
    old22 = [v["series_id"] for v in FL.chain(22, 11)["versions"] if v["model"] == "HAR-J" and v["role"] == "exact"]
    assert old22 == ["T1c10.J1b"]
    vs22 = {v["series_id"]: v for v in versions(plans[22]) if v["model"] == "HAR-J"}
    assert vs22[old22[0]]["role"].startswith("extra:прежняя точная") and vs22[old22[0]]["r4"]["roles"] == []
    assert vs22["UPR8.HJ22.N1"]["numbers"]["m17_dev"] < vs22[old22[0]]["numbers"]["m17_dev"]
    assert "T1-FULL-FINAL" in vs22 and vs22["T1-FULL-FINAL"]["r4"]["roles"] == []  # FINAL — отдельной строкой
    assert got[(1, "XGBoost")] == "T2S5.S1" and got[(22, "XGBoost")] == "T2S4.Kc"


def test_mutation_pin_returned_is_caught():
    """Мутант «PIN вернули»: прежняя точная с меткой (92) п. 3 при меньшем dev у принятой версии. Старый гейт молчит, действующий — ловит."""
    vs = [ver("M", "OLD", 0.3802, "exact"), ver("M", "NEW", 0.3774, "simple", True)]
    vs[0]["r4"] = {"decision": f"{OLD_PIN}: точная прежняя"}
    assert old_gate_with_pin("T", 5, vs) == []
    got = R4._most_accurate_gate("T", 5, vs)
    assert got and "NEW" in got[0]


def test_mutation_exact_not_minimum_dev_on_real_plan_is_caught(plans):
    """Мутант на боевом плане: роли h5 XGBoost / HAR-J возвращены прежним версиям — `_validate` отказывает по (59)."""
    for (h, m), sid in EXACT_126.items():
        pl = copy.deepcopy(plans[h])
        team = next(t for t, tp in pl["teams"].items() if any(v["model"] == m for v in tp["versions"]))
        vs = pl["teams"][team]["versions"]
        for v in vs:
            if v["model"] == m and v["series_id"] == sid:
                v["role"] = "extra:x"
            if v["model"] == m and v["series_id"] == PREV_EXACT[(h, m)]:
                v["role"] = "exact"
        bl = R4._validate(team, h, vs, DOCS)
        assert any("(59)" in b and sid in b for b in bl), (h, m, bl)
