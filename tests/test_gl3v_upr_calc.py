"""Р2-U: регистрация до счёта, отказ без регистрации и при смене кода, спецификация T2 из меты dev-ряда, dev-часть ряда T1 побитно. Реестр и ряды — tmp."""
from __future__ import annotations

import dataclasses
from datetime import datetime

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.upr import calc, nums, series, spec as S

HAR, X5, X22 = S.CELLS


def test_register_all_three_pairs_idempotent(tmp_path):
    reg = tmp_path / "REESTR.csv"
    assert calc.register_all(reg) == 3 and calc.register_all(reg) == 0
    rows = [r for r in reestr.read(reg) if r["kind"] == "reg"]
    assert [(r["id"], r["h"], r["scope"], r["cycle"]) for r in rows] == [("T1U.K6x0", "1", "full", "U"), ("T2U.Kv.r2", "5", "full", "U"),
                                                                       ("T2U.Kv", "22", "full", "U")]


def test_compute_refuses_without_registration_and_writes_nothing(tmp_path):
    with pytest.raises(SystemExit, match="нет строки реестра"):
        calc.compute(HAR, out=tmp_path / "U", reg=tmp_path / "REESTR.csv")
    assert not (tmp_path / "U").exists()


def test_compute_refuses_if_code_changed_after_registration(tmp_path, monkeypatch):
    reg = tmp_path / "REESTR.csv"
    calc.register_all(reg)
    monkeypatch.setattr(calc, "code_sha", lambda team: "другой-код")
    with pytest.raises(SystemExit, match="изменены после регистрации"):
        calc.compute(HAR, out=tmp_path / "U", reg=reg)
    assert not (tmp_path / "U").exists()


@pytest.mark.parametrize("cell,hp,trees,cols8", [(X5, "h0", "es1000", True), (X22, "json", "es_json", True)])
def test_t2_spec_is_dev_series_spec(cell, hp, trees, cols8):
    sp = calc.spec_of(cell)
    assert (sp.hp, sp.trees, sp.cols8, sp.split, sp.level, sp.feat, sp.target) == (hp, trees, cols8, "p1", "S0", "mix", "abs")


def test_params_sha_depends_on_spec_and_horizon(monkeypatch):
    a, orig = calc.params_sha(X5), calc.spec_of
    assert calc.params_sha(X22) != a
    monkeypatch.setattr(calc, "spec_of", lambda c: dataclasses.replace(orig(c), cols8=False))  # подмена: 234 входа вместо 8
    assert calc.params_sha(X5) != a


def test_t1_full_series_dev_part_is_recorded_dev_series_bitwise(tmp_path):
    reg, out = tmp_path / "REESTR.csv", tmp_path / "U"
    calc.register_all(reg)
    t_reg = datetime.fromisoformat([r for r in reestr.read(reg) if r["kind"] == "reg"][0]["time"]).timestamp()
    calc.compute(HAR, out=out, reg=reg)
    p = out / "T1U.K6x0_h1.parquet"
    assert p.stat().st_mtime >= t_reg, "ряд записан раньше регистрации"
    eq = nums.dev_equal(series.load(HAR.uid, 1, out), series.load(HAR.simple_dev, 1))
    assert eq["n_missing"] == 0 and eq["max_rel"] == 0.0 and eq["n_dev"] > 20000
    assert [r["kind"] for r in reestr.read(reg) if r["id"] == HAR.uid] == ["reg", "res"]
    calc.compute(HAR, out=out, reg=reg)  # повтор: ряд не пересчитывается, строка res не дублируется
    assert [r["kind"] for r in reestr.read(reg) if r["id"] == HAR.uid] == ["reg", "res"]
