"""Лист Р, замечание 1 проверки: число деревьев, листьев и моделей считается по уникальным парам (якорь, зерно), якорь 2021 есть и в dev-, и в add-json.

Синтетика с известным ответом (два json с общим якорем) + мутант (копия `razl_data.py` без дедупликации) + реальные ряды против независимого источника (столбец `trees` parquet).
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from models_v2.gl3v.xgbfix import razl_data as D, razl_files as F

SRC = Path(D.__file__)


def _j(anchors_trees: dict, seed: int = 42) -> dict:
    return {"seed": seed, "cfg": {"cap": 200, "depth": 1, "refit": 1}, "hp": {}, "features": ["a", "b"],
            "models": [{"anchor": a, "seed": seed, "trees": t, "leaves": 2 * t} for a, t in anchors_trees.items()]}


DEV, ADD = _j({2020: 100, 2021: 200}), _j({2021: 200, 2022: 50})  # якорь 2021 в обоих файлах — одна и та же модель


def test_shared_anchor_counted_once_known_answer():
    m = D.summarize([DEV, ADD])
    assert m["n_models"] == 3  # 2020, 2021, 2022 — не 4
    assert m["trees_mean"] == pytest.approx((100 + 200 + 50) / 3) and m["leaves_mean"] == pytest.approx(2 * (100 + 200 + 50) / 3)
    assert (m["trees_min"], m["trees_max"]) == (50, 200)
    other = D.summarize([DEV, _j({2021: 200, 2022: 50}, seed=43)])  # другое зерно — другая модель: считается отдельно
    assert other["n_models"] == 4


def test_same_anchor_and_seed_with_different_model_is_refused():
    with pytest.raises(ValueError):
        D.summarize([DEV, _j({2021: 199, 2022: 50})])  # «повторное» обучение 2021 не совпало — молча не усредняем


def test_dedup_mutant_is_caught(tmp_path):
    text = SRC.read_text(encoding="utf-8")
    old = 'k = (m["anchor"], m["seed"])'
    assert text.count(old) == 1, "фрагмент мутации не найден"
    p = tmp_path / "razl_data_mut.py"
    p.write_text(text.replace(old, 'k = (len(seen), m["seed"])'), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("razl_data_mut", p)
    mut = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mut)
    assert mut.summarize([DEV, ADD])["n_models"] == 4  # мутант считает якорь дважды
    assert D.summarize([DEV, ADD])["n_models"] == 3


def _parquet_trees(key: str) -> dict:
    """Независимый источник: столбец `trees` рядов (все файлы ряда — dev и add), по уникальным (шаг, зерно); строки позже 2025 не читаются."""
    out = {}
    for grp, seed in zip(D.SERIES[key], D.SEEDS):
        for p in grp:
            d = pd.read_parquet(p, columns=["date", "step", "trees"], filters=[("date", "<=", pd.Timestamp("2025-12-31"))]).drop_duplicates("step")
            for s, t in zip(d["step"], d["trees"]):
                assert out.setdefault((int(s), seed), int(t)) == int(t)  # повторное обучение якоря 2021 в add — то же число деревьев
    return out


@pytest.mark.parametrize("key,n", [("K2", 27), ("I5", 27), ("XL6", 27), ("I120", 27), ("L6", 15)])
def test_real_models_unique_and_trees_equal_series_column(key, n):
    m = D.meta(key)
    raw = [(x["anchor"], x["seed"]) for f in m["files"] for x in json.loads((D.ROOT / f).read_text(encoding="utf-8"))["models"]]
    assert m["n_models"] == len(set(raw)) == n
    if key in D.SERIES:  # ряд в parquet есть: число деревьев модели = столбец trees
        t = list(_parquet_trees(key).values())
        assert len(t) == n and m["trees_mean"] == pytest.approx(sum(t) / len(t)) and (m["trees_min"], m["trees_max"]) == (min(t), max(t))


def test_xl6_equals_h5_card_and_series_trees_function():
    m = D.meta("XL6")
    assert round(m["trees_mean"], 1) == 180.1 and round(m["leaves_mean"], 1) == 360.2 and m["n_models"] == 27  # карточка H5: h5_summary.csv, раздел 6 KARTOCHKA_XL6K1.md
    s = pd.read_csv(D.ROOT / "docs/plany/xgb/h5/h5_summary.csv").set_index("key")["value"]
    assert m["trees_mean"] == pytest.approx(float(s["trees_mean"])) and m["leaves_mean"] == pytest.approx(float(s["leaves_mean"]))
    assert (m["trees_min"], m["trees_max"]) == (int(s["trees_min"]), int(s["trees_max"]))
    assert F.series_trees("KVR2") and len(F.series_trees("KVR2")) == 27  # узлы 1–3 — по столбцу trees (уникальные пары по построению)
