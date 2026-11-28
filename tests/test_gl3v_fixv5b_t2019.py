"""Р5-FIXV2 (класс б): тест 2019 читает `files_by_window` манифеста FIX (T3S2.R2: dev + добавка 2022–2025 склеиваются по строкам на зерно)."""
import pytest

from models_v2.gl3v.t2019 import calc, spec


def _unit(h, model):
    return next(u for u in spec.fix_versions(h) if u["model"] == model and u["series_id"].startswith("T3"))


def test_unit_carries_files_by_window_of_manifest():
    u = _unit(5, "LightGBM")
    assert u["files_by_window"]["full"][0] == ["data/regen/gl3v/T3/T3S2.R2.h5.s42.parquet", "data/regen/gl3v/T3/T3S2.R2.full.h5.s42.parquet"]
    assert len(u["files_by_window"]["full"]) == 3
    assert "files_by_window" not in next(x for x in spec.fix_versions(1) if x["model"] == "XGBoost")  # у версий без поля ключа нет


def test_t3s2_r2_three_seeds_and_m17_equals_manifest():
    u = _unit(5, "LightGBM")
    assert len(calc.unit_frames({**u, "src": "fix"})) == 3  # три зерна, а не шесть файлов
    assert calc.check_manifest(u) == pytest.approx(0.6357225709135929, abs=1.5e-4)  # число манифеста = пересчёт из рядов


def test_mutation_files_by_window_ignored_is_caught():
    u = dict(_unit(5, "LightGBM"))
    u.pop("files_by_window")
    with pytest.raises(ValueError, match="манифест"):
        calc.check_manifest(u)
