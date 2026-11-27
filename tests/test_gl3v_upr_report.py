"""Р2-U: U_REPORT — `--check` читает и не пишет, ловит подмену числа и ряда, не зависит от поздних записей реестра и M17_ALL.csv (класс № 215),
ворота записи отказывают при расхождении dev-части; знак и оговорка о 2022. Файлы отчёта копируются в tmp."""
from __future__ import annotations

import hashlib
import json
import shutil

import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.upr import __main__ as cli, nums, render, report, spec as S


def _sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture
def tmp_report(tmp_path, monkeypatch):
    for n in ("MD", "TAB", "META"):
        src = getattr(report, n)
        dst = tmp_path / src.name
        shutil.copy(src, dst)
        monkeypatch.setattr(report, n, dst)
    return tmp_path


def test_check_ok_on_real_files_and_writes_nothing():
    before = {p.name: _sha(p) for p in S.DOCS.glob("U_*")}
    assert report.check() == 0
    assert {p.name: _sha(p) for p in S.DOCS.glob("U_*")} == before


def test_check_catches_substituted_number(tmp_report):
    t = report.MD.read_text()
    assert "0.4204" in t
    report.MD.write_text(t.replace("0.4204", "0.4205", 1))
    assert report.check() == 1


def test_check_catches_substituted_table_number(tmp_report):
    t = pd.read_csv(report.TAB)
    t.loc[0, "m17_full"] += 1e-4
    report.TAB.write_text(t.to_csv(index=False))
    assert report.check() == 1


def test_check_catches_changed_input_series(tmp_report):
    m = json.loads(report.META.read_text())
    k = next(iter(m["inputs"]))
    m["inputs"][k] = "0" * 64
    report.META.write_text(json.dumps(m))
    assert report.check() == 1


def test_check_independent_of_later_registry_rows_and_of_m17_all(tmp_report, monkeypatch, tmp_path):
    monkeypatch.setattr(reestr, "n_program", lambda *a, **k: 10**6)  # после записи отчёта реестр вырос
    bad = tmp_path / "M17_ALL.csv"
    t = pd.read_csv(report.M17_ALL)
    t["M17"] = t["M17"] + 0.01  # после записи таблицы М17 пересобраны волной 2b
    t.to_csv(bad, index=False)
    monkeypatch.setattr(report, "M17_ALL", bad)
    assert report.check() == 0


def test_write_refuses_when_dev_part_differs(monkeypatch):
    monkeypatch.setattr(nums, "dev_equal", lambda new, dev: {"n_dev": 10, "n_missing": 0, "max_rel": 1e-9})
    with pytest.raises(SystemExit, match="не совпадает с записанным dev-рядом"):
        report.build()


def test_write_refuses_when_precise_does_not_reproduce_m17_all():
    res = [nums.cell_stats(c) for c in S.CELLS]
    csvv = report.csv_check(res)
    csvv["har_h1"]["m17"] += 1e-3
    assert any("не воспроизводит" in b for b in report.gates(res, csvv))


def test_unknown_flag_refused_without_action(capsys):
    before = {p.name: _sha(p) for p in S.DOCS.glob("U_*")}
    for flag in ("--chek", "--help-me", "--write --check"):
        with pytest.raises(SystemExit) as e:
            cli.main(flag.split())
        assert e.value.code == 2
    assert {p.name: _sha(p) for p in S.DOCS.glob("U_*")} == before


def test_pct_sign_plus_means_first_better():
    assert render.PCT(0.9, 1.0) == pytest.approx(10.0) and render.PCT(1.1, 1.0) == pytest.approx(-10.0)


def _fake(g_all_better: bool, x22_better: bool) -> dict:
    yrs = list(S.FULL_YEARS)
    mk = lambda m, x22: {"m17": m, "by_year": pd.Series(m, index=yrs), "crisis": {"без 2022": x22}, "n_impr": 5, "n_worse": 12, "n_eq": 0,  # noqa: E731
                         "max": 1.0, "max_ticker": "X"}
    a = mk(1.0, 1.0)
    b = mk(0.9 if g_all_better else 1.1, 0.9 if x22_better else 1.1)
    cell = S.CELLS[1]
    return {"cell": cell, "goal": 2.0, "full": {"a": a, "b": b, "d1": pd.Series({"a": 1.0, "b": 1.0})}, "decision": {"recommended": "простая"},
            "params": {"precise": 234, "simple": 8}, "p1_dev": 0.5}


def test_why_flags_sign_flip_without_2022_both_directions():
    secs = {"simple": 1.0, "precise": 2.0}
    assert "Знак разности меняется без 2022" in "\n".join(render.why(_fake(True, False), secs))
    assert "Знак разности меняется без 2022" in "\n".join(render.why(_fake(False, True), secs))
    assert "Знак разности меняется" not in "\n".join(render.why(_fake(True, True), secs))
