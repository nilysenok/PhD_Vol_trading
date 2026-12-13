"""Генератор таблиц главы 2: числа идут из файлов (мутант «число вписано в генератор»), --check ничего не пишет и не зависит от
переизданных манифестов, подмена таблицы или источника ловится, размеры файлов и функций."""
from __future__ import annotations

import ast
import copy
import json
import shutil
from pathlib import Path

import pytest

from models_v2.gl3v.t2tab import build, collect, src, t_feat

GEN = sorted((src.GL / "t2tab").glob("*.py"))


def _snap() -> dict:
    return json.loads((src.OUT / build.SNAP).read_text())


def numeric_literals(text: str) -> set:
    return {n.value for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool)}


def _result_values(snap: dict) -> set:
    vals = {int(r["params"]) for r in snap["slozhnost"] if r["params"].isdigit() and int(r["params"]) > 1000}
    for h in snap["fix"].values():
        for v in h["versions"]:
            vals |= {x for x in (v["m17_full_cal"], v["m17_full_raw"]) if x}
    return vals


def test_no_result_number_is_typed_into_generator():
    vals = _result_values(_snap())
    assert len(vals) > 10
    for p in GEN:
        assert not (numeric_literals(p.read_text()) & vals), p.name


def test_scanner_catches_mutant_with_typed_number():
    snap = _snap()
    typed = next(iter(sorted(v for v in _result_values(snap) if isinstance(v, int))))
    assert typed in numeric_literals(f"def f():\n    return {typed}\n") & _result_values(snap)


def test_models_table_follows_snapshot_n_inputs():
    snap = _snap()
    cols = src.config()["feature_cols"]
    base = t_feat.t25_models(snap["fix"], snap["slozhnost"], len(cols))
    mut = copy.deepcopy(snap)
    hit = [v for v in mut["fix"]["5"]["versions"] if v["model"] == "XGBoost" and v["recommended"]]  # (59): роли simple у XGBoost h5 нет — рекомендованная версия из снимка
    assert len(hit) == 1
    hit[0]["n_inputs"] = 4242.0
    new = t_feat.t25_models(mut["fix"], mut["slozhnost"], len(cols))
    assert [r for r in base if r["features_fact"] == 4242] == [] and [r for r in new if r["features_fact"] == 4242]


def test_every_final_model_has_fact_and_reason():
    rows = list(__import__("csv").DictReader(open(src.OUT / "2_5_modeli.csv", encoding="utf-8")))
    boost = [r for r in rows if r["model"] in ("XGBoost", "LightGBM") and r["recommended"] == "да"]
    assert {(r["h"], r["model"]) for r in boost} == {(str(h), m) for h in (1, 5, 22) for m in ("XGBoost", "LightGBM")}
    assert all(r["features_fact"] and r["reason"] for r in rows if r["model"] != "GJR-GARCH")


def test_gbm_three_horizons():
    rows = list(__import__("csv").DictReader(open(src.OUT / "2_8_gbm.csv", encoding="utf-8")))
    for m in ("XGBoost", "LightGBM"):
        for h in ("1", "5", "22"):
            ps = {r["parameter"] for r in rows if r["model"] == m and r["h"] == h}
            assert {"learning_rate", "n_estimators", "число признаков", "калибровка (КЛ)", "окна обучения и переобучение"} <= ps, (m, h)
    assert all(r["original_range"] for r in rows if r["parameter"] == "learning_rate")


def _copy_out(tmp_path: Path) -> Path:
    d = tmp_path / "CH2"
    shutil.copytree(src.OUT, d)
    return d


def test_check_green_and_writes_nothing(tmp_path):
    d = _copy_out(tmp_path)
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in d.iterdir()}
    assert build.check(d) == []
    assert before == {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in d.iterdir()}


def test_check_independent_of_reissued_manifests(tmp_path, monkeypatch):
    d = _copy_out(tmp_path)
    boom = lambda *a, **k: (_ for _ in ()).throw(AssertionError("check читает живые манифесты"))  # noqa: E731
    for n in ("fix_extract", "slozhnost", "hp_rows", "collect"):
        monkeypatch.setattr(collect, n, boom)
    real_sha = src.sha
    soft = set(_snap()["pins_soft"])
    monkeypatch.setattr(src, "sha", lambda p: "переиздан" if src.rel(p) in soft else real_sha(p))
    assert build.check(d) == []


def test_check_catches_tampered_table_and_changed_source(tmp_path):
    d = _copy_out(tmp_path)
    f = d / "2_8_gbm.csv"
    lines = f.read_text().split("\n")
    assert len(lines) > 2 and lines[1]  # подмена берётся из самой таблицы, не из литерала прежнего выпуска
    lines[1] += "ПОДМЕНА"
    f.write_text("\n".join(lines))
    assert any("2_8_gbm" in m for m in build.check(d))
    d2 = _copy_out(tmp_path / "b")
    s = json.loads((d2 / build.SNAP).read_text())
    s["pins_hard"]["DISS/ISHODNYE.csv"] = "0" * 64
    (d2 / build.SNAP).write_text(json.dumps(s))
    assert any("ISHODNYE" in m for m in build.check(d2))


@pytest.mark.parametrize("p", GEN, ids=lambda p: p.name)
def test_sizes(p):
    text = p.read_text()
    assert len(text.splitlines()) <= 200
    for n in ast.walk(ast.parse(text)):
        if isinstance(n, ast.FunctionDef):
            assert n.end_lineno - n.lineno + 1 <= 40, f"{p.name}:{n.name}"
