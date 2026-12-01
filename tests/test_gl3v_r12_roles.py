"""Р9-R12 (Р9-T12b): роли самостоятельных моделей по (134), (126), (135) — упрощения UPR8 как «простая / рекомендованная»; «точная» — наименьшая М17 dev среди принятых версий (вычисляется, не литерал): у HAR-J h22 это UPR8.HJ22.N1, J1b — «прежняя точная и простая (вытеснена по (126))»; прежняя простая — отдельная строка.

Числа версий сверяются с решениями клеток `UPR8/decisions_*.json` (другой путь, чем пересчёт из рядов); вердикт — строка реестра, без неё рекомендованная отказывает; наложение `FIX_R12_SPEC.csv` — отдельные тесты.
Мутанты: «точная» оставлена прежней при более точной принятой, подмена КЛ версии, снятие вердикта, решение (42) не принято, patch без строки, дубль new."""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import pytest

from models_v2.gl3v.common import fix_h, fix_h_r4 as R4, fix_h_s12 as S12

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/otchety/gl3v"
H = {"UPR8.HJ22.N1": 22, "UPR8.XG1.I120": 1, "UPR8.XG5.I5": 5, "UPR8.XG22.L6": 22, "UPR8.LG5.GF175": 5}
MODEL = {"UPR8.HJ22.N1": "HAR-J", "UPR8.XG1.I120": "XGBoost", "UPR8.XG5.I5": "XGBoost", "UPR8.XG22.L6": "XGBoost", "UPR8.LG5.GF175": "LightGBM"}
EXACT_KEYS = [(1, "XGBoost"), (5, "XGBoost"), (5, "LightGBM"), (22, "HAR-J"), (22, "XGBoost")]  # клетки, где есть точная; её id вычисляется по (126)
PRIOR_SIMPLE = {(5, "XGBoost"): "T2S5.K2", (5, "LightGBM"): "T3S4.h5.S1"}  # прежняя простая — отдельная строка; в остальных клетках она и была точной


@pytest.fixture(scope="module")
def plans():
    return {h: fix_h.plan(h) for h in (1, 5, 22)}


def _versions(plans, h, model):
    return [v for t in plans[h]["teams"].values() for v in t["versions"] if v["model"] == model]


@pytest.mark.parametrize("sid", S12.IDS)
def test_upr8_version_is_recommended_simple(plans, sid):
    """UPR8 — рекомендованная и простейшая версия клетки; у HAR-J h22 она же и точная по (126), (135): роль «exact»."""
    h, m = H[sid], MODEL[sid]
    vs = _versions(plans, h, m)
    rec = [v for v in vs if v["recommended"]]
    assert len(rec) == 1 and rec[0]["series_id"] == sid
    if sid == "UPR8.HJ22.N1":
        assert rec[0]["role"] == "exact" and rec[0]["r4"]["roles"] == ["exact", "simplest", "recommended"]
    else:
        assert rec[0]["role"] == "simple" and rec[0]["r4"]["roles"] == ["simplest", "recommended"]


def _exact_by_126(vs) -> bool:
    """(126): роль «exact» одна и у версии с наименьшей М17 dev среди принятых (все, кроме справочных строк «extra:справочно»)."""
    acc = [v for v in vs if not v["role"].startswith("extra:справочно")]
    ex = [v for v in vs if v["role"] == "exact"]
    return len(ex) == 1 and ex[0]["numbers"]["m17_dev"] == min(v["numbers"]["m17_dev"] for v in acc)


@pytest.mark.parametrize("key", EXACT_KEYS)
def test_exact_is_minimum_dev_by_126(plans, key):
    h, m = key
    vs = _versions(plans, h, m)
    ex = [v for v in vs if v["role"] == "exact"]
    assert _exact_by_126(vs) and "exact" in ex[0]["r4"]["roles"]


def test_har_j_h22_exact_is_n1_and_j1b_is_displaced_by_126(plans):
    vs = {v["series_id"]: v for v in _versions(plans, 22, "HAR-J")}
    n1, j1b = vs["UPR8.HJ22.N1"], vs["T1c10.J1b"]
    assert n1["numbers"]["m17_dev"] < j1b["numbers"]["m17_dev"] and n1["role"] == "exact" and n1["recommended"]  # 0,532234 < 0,532317
    assert j1b["role"].startswith("extra:прежняя точная и простая") and "(126)" in j1b["role"] and not j1b["recommended"] and j1b["r4"]["roles"] == []


def test_mutation_exact_left_prior_when_more_accurate_accepted_is_caught(plans):
    """Мутант: «точная» оставлена прежней (J1b), хотя принятая N1 точнее; и мутант «роль exact у версии, не минимальной по dev»."""
    vs = copy.deepcopy(_versions(plans, 22, "HAR-J"))
    assert _exact_by_126(vs)
    for v in vs:
        v["role"] = {"UPR8.HJ22.N1": "simple", "T1c10.J1b": "exact"}.get(v["series_id"], v["role"])
    assert not _exact_by_126(vs)
    vs2 = copy.deepcopy(_versions(plans, 5, "XGBoost"))
    for v in vs2:
        if v["role"] == "exact":
            v["numbers"]["m17_dev"] = 9.0
    assert not _exact_by_126(vs2)


@pytest.mark.parametrize("key", sorted(PRIOR_SIMPLE))
def test_prior_simple_is_separate_row(plans, key):
    h, m = key
    v = next(v for v in _versions(plans, h, m) if v["series_id"] == PRIOR_SIMPLE[key])
    assert v["role"].startswith("extra:прежняя простая") and not v["recommended"] and v["r4"]["roles"] == []


@pytest.mark.parametrize("sid", [s for s in S12.IDS if s != "UPR8.HJ22.N1"])
def test_numbers_equal_decisions_json(plans, sid):
    """М17 dev и full версии (пересчёт из рядов) = числа решения клетки (независимый путь: отчёт листа UPR8)."""
    v = next(v for v in _versions(plans, H[sid], MODEL[sid]) if v["series_id"] == sid)
    cell = S12.CELLS[sid][0]
    assert v["problems"] == [] and abs(v["numbers"]["m17_dev"] - S12.step(sid)["m17_dev"]) < 1e-9
    assert abs(v["numbers"]["m17_full"] - S12.decisions(cell)["full"]["m17_cand"]) < 1e-9 and v["kl"] == S12.CELLS[sid][2]


def test_mutation_wrong_kl_changes_numbers(monkeypatch):
    sid = "UPR8.XG1.I120"
    good = R4.build_new("T2", 1, {"model": "XGBoost", "role": "simple", "series_id": sid, "kl": "KL1"})["numbers"]["m17_dev"]
    monkeypatch.setitem(S12.CELLS, sid, ("XG1", "I120", "KL0", 120))
    bad = R4.build_new("T2", 1, {"model": "XGBoost", "role": "simple", "series_id": sid, "kl": "KL0"})["numbers"]["m17_dev"]
    assert abs(good - S12.step(sid)["m17_dev"]) < 1e-9 and abs(bad - S12.step(sid)["m17_dev"]) > 1e-3  # проверка чисел против решения ловит подмену КЛ


def test_mutation_no_verdict_refuses_recommended(monkeypatch):
    monkeypatch.setattr(S12.V, "read_registry", lambda *a, **k: [])
    pl = fix_h.plan(1)
    assert any("UPR8.XG1.I120" in b and "ждёт проверки (R12)" in b for b in fix_h.blockers(pl))


def test_verdict_with_remarks_accepted(plans):
    for sid in ("UPR8.XG5.I5", "UPR8.LG5.GF175"):
        v = next(v for v in _versions(plans, H[sid], MODEL[sid]) if v["series_id"] == sid)
        assert v["verify"]["required"]["status"] == "с замечаниями"  # замечания проверки (11/17 бумаг; порог 14/17) печатаются, не скрываются


def test_h1_and_h5_ready_h22_names_obstacles(plans):
    assert fix_h.blockers(plans[1]) == [] and fix_h.blockers(plans[5]) == []
    bl = fix_h.blockers(plans[22])
    missing = [p for p in S12.HJ22_FILES if not p.exists()]
    assert (not missing and bl == []) or all(any(p.name in b and "нет файла ряда" in b for b in bl) for p in missing)


def test_accepted_42_requires_winner_in_decisions(tmp_path):
    (tmp_path / "UPR8").mkdir()
    d = json.loads((DOCS / "UPR8/decisions_XG5.json").read_text(encoding="utf-8"))
    assert S12.accepted(DOCS, 5, "UPR8.XG5.I5") is True
    d["winner"] = "UPR8.XG5.I6"
    (tmp_path / "UPR8/decisions_XG5.json").write_text(json.dumps(d), encoding="utf-8")
    assert S12.accepted(tmp_path, 5, "UPR8.XG5.I5") is False and S12.accepted(tmp_path / "net", 5, "UPR8.XG5.I5") is False
    assert R4.accepted_42(tmp_path, 5, "UPR8.XG5.I5", "KL1") is False


def _spec(tmp_path, rows):
    (tmp_path / "FIX").mkdir(exist_ok=True)
    with open(tmp_path / S12.SPEC12, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["h", "team", "model", "role", "series_id", "kl", "rec", "source", "decision"])
        w.writeheader()
        w.writerows(rows)


BASE = [{"h": "5", "team": "T2", "model": "XGBoost", "role": "simple", "series_id": "A", "kl": "KL1", "rec": "да", "source": "new", "decision": "d0"}]
PATCH = {"h": "5", "team": "T2", "model": "XGBoost", "role": "extra:x", "series_id": "A", "kl": "KL1", "rec": "нет", "source": "patch", "decision": "d1"}
NEW = {"h": "5", "team": "T2", "model": "XGBoost", "role": "simple", "series_id": "B", "kl": "KL1", "rec": "да", "source": "new", "decision": "d2"}


def test_overlay_patch_new_and_missing_file(tmp_path):
    assert S12.overlay(BASE, tmp_path) == BASE  # файла нет — без изменений
    _spec(tmp_path, [PATCH, NEW])
    out = S12.overlay(BASE, tmp_path)
    assert [(r["series_id"], r["role"], r["rec"]) for r in out] == [("A", "extra:x", "нет"), ("B", "simple", "да")] and out[0]["decision"] == "d0 · R12 (134): d1" and BASE[0]["role"] == "simple"


def test_mutation_overlay_patch_without_row_and_duplicate_new_refuse(tmp_path):
    _spec(tmp_path, [PATCH | {"series_id": "Z"}])
    with pytest.raises(ValueError, match="нет строки для patch"):
        S12.overlay(BASE, tmp_path)
    _spec(tmp_path, [NEW | {"series_id": "A"}])
    with pytest.raises(ValueError, match="уже есть"):
        S12.overlay(BASE, tmp_path)


def test_merge_writes_overlay_into_spec_and_removes_overlay(tmp_path):
    (tmp_path / "FIX").mkdir()
    head = ["h", "team", "model", "role", "series_id", "kl", "rec", "source", "decision"]
    with open(tmp_path / "FIX/FIX_R4_SPEC.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, head, lineterminator="\n")
        w.writeheader()
        w.writerows([BASE[0] | {"source": "old"}])
    _spec(tmp_path, [PATCH, NEW])
    want = S12.overlay([BASE[0] | {"source": "old"}], tmp_path)
    assert S12.merge(tmp_path) == 0 and not (tmp_path / S12.SPEC12).exists()
    with open(tmp_path / "FIX/FIX_R4_SPEC.csv", encoding="utf-8", newline="") as f:
        assert list(csv.DictReader(f)) == want
    assert S12.overlay(want, tmp_path) == want and S12.merge(tmp_path) == 2  # повтор без наложения — отказ, спецификация не тронута


def test_live_overlay_merge_gives_same_plan_rows():
    """Слияние не меняет план: строки спецификации после наложения живого файла = строки, которые читает `R4.apply`."""
    with open(DOCS / "FIX/FIX_R4_SPEC.csv", encoding="utf-8", newline="") as f:
        base = list(csv.DictReader(f))
    merged = S12.overlay(base, DOCS)  # до слияния — наложение живого файла, после — файла нет и строки уже в спецификации
    assert {r["series_id"] for r in merged} >= set(S12.IDS) and len(merged) == len({(r["h"], r["team"], r["series_id"], r["kl"]) for r in merged})


def test_live_spec_rows_match_cells():
    rows = []
    if (DOCS / S12.SPEC12).exists():
        with open(DOCS / S12.SPEC12, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    if rows:  # наложение ещё не слито в FIX_R4_SPEC.csv
        assert sorted(r["series_id"] for r in rows if r["source"] == "new") == sorted(S12.IDS)
        assert all(r["rec"] == "да" for r in rows if r["source"] == "new") and all(r["rec"] == "нет" for r in rows if r["source"] == "patch")
    else:
        with open(DOCS / "FIX/FIX_R4_SPEC.csv", encoding="utf-8", newline="") as f:
            spec = list(csv.DictReader(f))
        assert sorted(r["series_id"] for r in spec if r["series_id"].startswith("UPR8.")) == sorted(S12.IDS)
