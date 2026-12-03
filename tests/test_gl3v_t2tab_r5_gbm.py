"""Р5-TAB2, таблица 2.8: целевая функция и метрика отбора XGBoost / LightGBM — из кода и метаданных, а не «из умолчаний»."""
from __future__ import annotations

import ast
import csv
import json
import re

from models_v2.gl3v.t2tab import src, t_loss

TRAIN = {"T3S2.R2": ("t3s2/fit.py", "fit_model"), "T3c5.F2f": ("t3/c2core.py", "fit_one"), "T3c3.F3": ("t3c3/fit.py", "fit_noes")}


def _fn(f: str, n: str):
    t = ast.parse((src.ROOT / "models_v2/gl3v" / f).read_text(encoding="utf-8"))
    return next((x for x in ast.walk(t) if isinstance(x, ast.FunctionDef) and x.name == n), None)


def _calls(fn, name: str) -> list:
    return [c for c in ast.walk(fn) if isinstance(c, ast.Call) and (c.func.attr if isinstance(c.func, ast.Attribute) else getattr(c.func, "id", "")) == name]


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
    lg = [r for r in rows if r["model"] == "LightGBM" and r["parameter"] == "метрика отбора"]
    for r in lg:  # по существу: что утверждает ячейка — решает код пути обучения версии (AST), а не слова «QLIKE»/«NOES»
        a = r["actual"]
        if r["series_id"] not in TRAIN:  # версия без пути в коде: ячейка ничего не утверждает
            assert a.startswith("нет источника"), a
            continue
        fn = _fn(*TRAIN[r["series_id"]])
        assert fn is not None, r["series_id"]
        kw = {k.arg for c in _calls(fn, "fit") for k in c.keywords}
        if "eval_set" in kw or _calls(fn, "early_stopping"):  # остановка есть: ячейка называет метрику и patience
            assert re.match(r"\w+ \(умолчание\) на блоке ES \(esy=\d", a) and re.search(r"patience \d+(?! не используется)", a), a
        else:  # остановки нет: метрику остановки ячейка не утверждает, источник числа деревьев — params-файл
            n = json.loads((src.ROOT / "moex_volatility/models/lightgbm/params_h22.json").read_text(encoding="utf-8"))["n_estimators"]
            m = re.search(r"n_estimators из [\w/.]*params_h22\.json \((\d+);", a)
            assert a.startswith("не применяется") and "qlike" not in a.lower() and "на блоке ES" not in a and m and int(m[1]) == n, a
    assert {r["series_id"] for r in lg} >= set(TRAIN)


def test_mutation_code_changed_gives_no_source_not_a_guess(tmp_path, monkeypatch):
    p = tmp_path / "steps.py"
    p.write_text("# PATIENCE убран\n", encoding="utf-8")
    monkeypatch.setattr(t_loss, "STEPS2", p)
    assert t_loss.code_facts()["xgb_patience"] is None
    obj, met = t_loss.xgb({"spec": {"target": "abs"}}, t_loss.code_facts())
    assert obj.startswith("нет источника") and met.startswith("нет источника")
