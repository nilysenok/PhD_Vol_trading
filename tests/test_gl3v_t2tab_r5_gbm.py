"""Р5-TAB2, таблица 2.8: целевая функция и метрика отбора XGBoost / LightGBM — из кода и метаданных, а не «из умолчаний»."""
from __future__ import annotations

import csv

from models_v2.gl3v.t2tab import src, t_loss


def _rows() -> list:
    with open(src.OUT / "2_8_gbm.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_known_answer_code_facts():
    f = t_loss.code_facts()
    assert f["xgb_patience"] == "50" and f["lgb_patience"] == "50" and f["xgb_eps"] == "1e-10" and f["lgb_eps"] == "1e-10" and f["lgb_qlike_eval"]


def test_xgb_text_on_synthetic_row_and_explicit_keys():
    f = {"xgb_patience": "50", "xgb_eps": "1e-10"}
    r = {"spec": {"target": "abs", "level": "S0", "split": "p1"}}
    obj, met = t_loss.xgb(r, f)
    assert "reg:squarederror" in obj and "ln RV_{t+h}" in obj and "не заданы" in obj and "patience 50" in met and "RMSE" in met
    obj2, _ = t_loss.xgb({**r, "explicit_loss_keys": ["objective"]}, f)
    assert "заданы явно: objective" in obj2


def test_real_rows_cover_every_boosting_row_without_default_wording():
    rows = [r for r in _rows() if r["parameter"] in ("целевая функция", "метрика отбора")]
    assert len(rows) == len([r for r in _rows() if r["parameter"] == "learning_rate"]) * 2
    assert not [r for r in rows if "извлечь из метаданных рядов не удалось" in r["actual"] or "в json не задана" in r["actual"]]
    x = [r["actual"] for r in rows if r["model"] == "XGBoost" and r["parameter"] == "метрика отбора"]
    assert x and all("patience 50" in a or a.startswith("нет источника") for a in x)
    q = [r["actual"] for r in rows if r["model"] == "LightGBM" and r["series_id"] == "T3c3.F3" and r["parameter"] == "метрика отбора"]
    assert q and all("QLIKE" in a and "NOES" in a for a in q)


def test_mutation_code_changed_gives_no_source_not_a_guess(tmp_path, monkeypatch):
    p = tmp_path / "steps.py"
    p.write_text("# PATIENCE убран\n", encoding="utf-8")
    monkeypatch.setattr(t_loss, "STEPS2", p)
    assert t_loss.code_facts()["xgb_patience"] is None
    obj, met = t_loss.xgb({"spec": {"target": "abs"}}, t_loss.code_facts())
    assert obj.startswith("нет источника") and met.startswith("нет источника")
