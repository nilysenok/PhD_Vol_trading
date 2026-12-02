"""Р12-R13: простая / рекомендованная LightGBM h22 `UPR10.LG22.T400` (толкование (136)): роли, числа, окна файлов, решение (42), наложение спецификации."""
import copy
import csv
import json
from pathlib import Path

import pytest

from models_v2.gl3v.common import fix_h, fix_h_r4 as R4, fix_h_s12 as S12, fix_h_s13 as S13, fix_h_src as S

SID = "UPR10.LG22.T400"


@pytest.fixture(scope="module")
def plan22():
    return fix_h.plan(22)


def _t3(pl):
    return {(v["series_id"], v["kl"]): v for v in pl["teams"]["T3"]["versions"]}


def test_release_is_13():
    """Закрытый R13 живёт в архиве; в дереве R14+ проверяем, что выпуск не ниже 13 (перевод с `== 13`)."""
    assert R4.RELEASE >= 13


def test_roles_t400_simple_recommended_f3_exact_not_recommended(plan22):
    vs = _t3(plan22)
    t4, f3 = vs[(SID, "KL0")], vs[("T3c3.F3", "KL0")]
    assert (t4["role"], t4["recommended"]) == ("simple", True)
    assert (f3["role"], f3["recommended"]) == ("exact", False)
    assert sum(v["recommended"] for v in vs.values()) == 1
    assert plan22["teams"]["T3"]["blockers"] == []
    assert fix_h.blockers(plan22) == []


def test_numbers_equal_decisions_and_files_by_window_named_dev_full(plan22):
    v = _t3(plan22)[(SID, "KL0")]
    d = S13.decisions()
    assert v["numbers"]["m17_dev"] == pytest.approx(S13.step()["m17_dev"], abs=1e-9)
    assert v["numbers"]["m17_full"] == pytest.approx(d["full"]["m17_cand"], abs=1e-9)
    fbw = v["files_by_window"]
    assert set(fbw) == {"dev", "full"} and len(fbw["dev"]) == len(fbw["full"]) == 3  # три зерна: класс № 223 (а)
    assert all(len(g) == 1 and ".dev." in g[0] for g in fbw["dev"]) and all(len(g) == 1 and ".full." in g[0] for g in fbw["full"])
    assert set(p for g in fbw["dev"] + fbw["full"] for p in g) == set(v["series"])  # каждый файл окна — в списке рядов манифеста (sha)
    assert v["problems"] == []


def test_verify_status_from_registry(plan22):
    assert _t3(plan22)[(SID, "KL0")]["verify"]["required"]["status"] in ("воспроизведено", "с замечаниями")
    st = S13.verify(SID, rows=[])
    assert "ждёт проверки" in st["required"]["status"]  # нет строки в реестре — не «воспроизведено»


def test_accepted_requires_winner_and_accepted_step(tmp_path):
    docs = tmp_path / "docs"
    (docs / "UPR10").mkdir(parents=True)
    d = S13.decisions()
    src = docs / "UPR10/decisions_LG22.json"
    src.write_text(json.dumps(d), encoding="utf-8")
    assert S13.accepted(docs, 22, SID) and R4.accepted_42(docs, 22, SID, "KL0")
    assert not S13.accepted(docs, 5, SID)
    bad = copy.deepcopy(d)
    bad["winner"] = "UPR10.LG22.T600"  # мутант: победитель другой — версия не принята
    src.write_text(json.dumps(bad), encoding="utf-8")
    assert not S13.accepted(docs, 22, SID)
    bad = copy.deepcopy(d)
    next(s for s in bad["steps"] if s["id"] == SID)["verdict"]["accepted"] = False
    src.write_text(json.dumps(bad), encoding="utf-8")
    assert not S13.accepted(docs, 22, SID)
    assert not S13.accepted(tmp_path / "нет", 22, SID)


def test_overlay_patch_and_new_known_answer(tmp_path):
    rows = [{"h": "22", "team": "T3", "model": "LightGBM", "role": "exact", "series_id": "T3c3.F3", "kl": "KL0", "rec": "да", "source": "old", "decision": "d0"}]
    (tmp_path / "FIX").mkdir()
    (tmp_path / S13.SPEC13).write_text("h,team,model,role,series_id,kl,rec,source,decision\n"
                                       "22,T3,LightGBM,exact,T3c3.F3,KL0,нет,patch,p1\n22,T3,LightGBM,simple,UPR10.LG22.T400,KL0,да,new,n1\n", encoding="utf-8")
    out = S13.overlay(rows, tmp_path)
    assert [(r["series_id"], r["role"], r["rec"]) for r in out] == [("T3c3.F3", "exact", "нет"), (SID, "simple", "да")]
    assert out[0]["decision"] == "d0 · R13 (136): p1" and rows[0]["rec"] == "да"  # исходные строки не изменены
    assert S13.overlay(rows, tmp_path / "нет") == rows  # нет файла — без изменений
    with pytest.raises(ValueError):
        S13.overlay(out, tmp_path)  # повторное наложение: строка new уже есть
    (tmp_path / S13.SPEC13).write_text("h,team,model,role,series_id,kl,rec,source,decision\n22,T3,LightGBM,exact,НЕТ,KL0,нет,patch,p\n", encoding="utf-8")
    with pytest.raises(ValueError):
        S13.overlay(rows, tmp_path)  # patch без строки


def test_r12_overlay_unchanged_after_refactor(tmp_path):
    rows = [{"h": "5", "team": "A", "model": "m", "role": "extra:x", "series_id": "A", "kl": "KL0", "rec": "да", "source": "old", "decision": "d0"}]
    (tmp_path / "FIX").mkdir()
    (tmp_path / S12.SPEC12).write_text("h,team,model,role,series_id,kl,rec,source,decision\n5,A,m,extra:x,A,KL0,нет,patch,d1\n", encoding="utf-8")
    assert S12.overlay(rows, tmp_path)[0]["decision"] == "d0 · R12 (134): d1"


def test_merged_spec_has_t400_rows_and_merge_mechanics(tmp_path):
    """Наложение R13 слито в `FIX_R4_SPEC.csv` (файла наложения нет); механика слияния — на временном дереве с синтетическим наложением."""
    assert not (S.DOCS / S13.SPEC13).exists()
    got = {(r["h"], r["series_id"]): (r["role"], r["rec"]) for r in csv.DictReader(open(S.DOCS / "FIX/FIX_R4_SPEC.csv", encoding="utf-8", newline=""))}
    assert got[("22", SID)] == ("simple", "да") and got[("22", "T3c3.F3")] == ("exact", "нет")
    docs = tmp_path
    (docs / "FIX").mkdir()
    head = "h,team,model,role,series_id,kl,rec,source,decision\n"
    (docs / "FIX/FIX_R4_SPEC.csv").write_text(head + "22,T3,LightGBM,exact,T3c3.F3,KL0,да,old,d0\n", encoding="utf-8")
    (docs / S13.SPEC13).write_text(head + "22,T3,LightGBM,exact,T3c3.F3,KL0,нет,patch,p1\n22,T3,LightGBM,simple,UPR10.LG22.T400,KL0,да,new,n1\n", encoding="utf-8")
    rows = list(csv.DictReader(open(docs / "FIX/FIX_R4_SPEC.csv", encoding="utf-8", newline="")))
    want = S13.overlay(rows, docs)
    assert S13.merge(docs) == 0 and not (docs / S13.SPEC13).exists()
    assert list(csv.DictReader(open(docs / "FIX/FIX_R4_SPEC.csv", encoding="utf-8", newline=""))) == want
    assert S13.merge(docs) == 2  # наложения больше нет — отказ


def test_candidate_not_exact_gate_clean_when_t400_dev_worse_than_f3(plan22):
    """(126): точная — с наименьшей М17 dev; T400 хуже F3 на dev, поэтому гейт «наиболее точная» чист; мутант «T400 лучше» — отказ."""
    vs = copy.deepcopy(plan22["teams"]["T3"]["versions"])
    assert R4._most_accurate_gate("T3", 22, vs) == []
    for v in vs:
        if v["series_id"] == SID:
            v["numbers"]["m17_dev"] = 0.5
    assert R4._most_accurate_gate("T3", 22, vs)


@pytest.mark.parametrize("h", [1, 5])
def test_other_horizons_untouched_by_r13(h):
    pl = fix_h.plan(h)
    assert fix_h.blockers(pl) == []
    assert all(v["series_id"] != SID for t in pl["teams"].values() for v in t["versions"])
