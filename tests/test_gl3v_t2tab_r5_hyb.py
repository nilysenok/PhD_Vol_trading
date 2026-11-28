"""Р5-TAB2, таблица 2.10: архивные QLIKE V1–V7, механизмы итогового гибрида (E1–E6, D1), итог цикла 4 по h, абляция."""
from __future__ import annotations

import csv
import shutil

import pytest

from models_v2.gl3v.t2tab import src, t_hyb4


def _rows() -> list:
    with open(src.OUT / "2_10_gibrid.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _fake_tab(tmp_path, years=range(2017, 2026)):
    """hybrid_strategies_v2.csv и strategies_v3.csv: V1 = год − 2016 (1…9) на всех h ⇒ среднее 5."""
    for name in ("hybrid_strategies_v2.csv", "strategies_v3.csv"):
        with open(tmp_path / name, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["year", "horizon", "V1_Adaptive", "V2_MultiVal", "V6_TrimmedW", "V7_Rolling", "SimpleAvg"])
            for h in (1, 5, 22):
                for y in years:
                    w.writerow([y, h, y - 2016, 2.0, 1.0, 1.0, 1.0])
    return tmp_path


def test_known_answer_archive_mean_on_synthetic_tables(tmp_path, monkeypatch):
    monkeypatch.setattr(t_hyb4, "TAB", _fake_tab(tmp_path))
    q = t_hyb4.archive_qlike("V1_Adaptive")
    assert [round(q[h][0], 12) for h in ("1", "5", "22")] == [5.0, 5.0, 5.0] and q["1"][1] == 9
    assert t_hyb4.cross_check() == {"V1_Adaptive": [], "V2_MultiVal": []}


def test_mutation_missing_year_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(t_hyb4, "TAB", _fake_tab(tmp_path, years=range(2017, 2025)))
    with pytest.raises(ValueError):
        t_hyb4.archive_qlike("V1_Adaptive")


def test_real_archive_v1_h1_and_all_seven_present():
    q = t_hyb4.archive_qlike("V1_Adaptive")["1"][0]
    assert round(q, 4) == 0.3796
    ids = {r["id"] for r in _rows() if r["part"] == "архив V1–V7"}
    assert ids == {"V1_Adaptive", "V2_MultiVal", "V3_Regime", "V4_Shrinkage", "V5_Combined", "V6_TrimmedW", "V7_Rolling_W20"}
    assert all("0.3796" in r["fact"] for r in _rows() if r["id"] == "V1_Adaptive")


def test_real_mechanisms_and_final_rows_known_cells():
    rows = _rows()
    mech = {r["id"]: r["fact"] for r in rows if r["part"] == "механизмы итогового гибрида (формулы)"}
    assert {"E1", "E2", "E3", "E4", "E5", "E6", "D1"} <= set(mech)
    assert "1/3" in mech["E1"] and "параметров: 0" in mech["E1"] and "нет источника" in mech["D1"]
    fin = {r["id"]: r["fact"] for r in rows if r["part"].startswith("итоговый гибрид, цикл 4")}
    assert "принята цепочка D1" in fin["h=1"] and "Абляция: без D1" in fin["h=1"] and "база B0 = LightGBM" in fin["h=1"]
    assert "резерв = HAR-C" in fin["h=5"] and "Абляций нет" in fin["h=5"] and "резерв = LightGBM" in fin["h=22"]


def test_mutation_base_letter_changed_changes_bases(tmp_path, monkeypatch):
    c4 = tmp_path / "C4"
    shutil.copytree(t_hyb4.C4, c4, ignore=shutil.ignore_patterns("*.csv", "*.parquet"))
    base = t_hyb4.bases()
    text = (c4 / "C4_FULL.md").read_text(encoding="utf-8").replace("резерв = LightGBM (B0 = L", "резерв = LightGBM (B0 = X")
    (c4 / "C4_FULL.md").write_text(text, encoding="utf-8")
    monkeypatch.setattr(t_hyb4, "C4", c4)
    assert base["22"] == "LightGBM" and t_hyb4.bases()["22"] == "XGBoost"


def test_mutation_sign_in_final_line_changes_row(tmp_path, monkeypatch):
    c4 = tmp_path / "C4"
    shutil.copytree(t_hyb4.C4, c4, ignore=shutil.ignore_patterns("*.csv", "*.parquet"))
    before = [r["fact"] for r in t_hyb4.final_by_h()]
    text = (c4 / "C4_FULL.md").read_text(encoding="utf-8").replace("F против неё -0.84 %", "F против неё +0.84 %")
    (c4 / "C4_FULL.md").write_text(text, encoding="utf-8")
    monkeypatch.setattr(t_hyb4, "C4", c4)
    assert [r["fact"] for r in t_hyb4.final_by_h()] != before
