"""Р3-T2H: упрощение h = 1 — регистрация до счёта, отказ без регистрации, сверка dev-части, отчёты против таблиц (`--check`)."""
from __future__ import annotations

import sys
from datetime import datetime

import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2h import fix_ready, hydr_report, simp, simp_out
from models_v2.gl3v.upr import spec as S


def test_register_idempotent_and_two_pairs_in_tmp_registry(tmp_path):
    reg = tmp_path / "r.csv"
    assert simp.register(reg) == 2 and simp.register(reg) == 0
    rows = [r for r in reestr.read(reg) if r["kind"] == "reg"]
    assert {r["id"] for r in rows} == {simp.CELL.uid, simp.CAL_ID} and {r["h"] for r in rows} == {"1"} and {r["scope"] for r in rows} == {"full"}


def test_compute_refused_without_registration_and_writes_nothing(tmp_path):
    reg = tmp_path / "empty.csv"
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="нет строки реестра"):
        simp.compute(out=out, reg=reg)
    assert not out.exists() or not list(out.iterdir())


def test_real_registration_before_series_files():
    """Порядок «регистрация → расчёт»: время строки реестра не позже mtime рядов T2H (Д5/D-11)."""
    rows = {r["id"]: r for r in reestr.read() if r["kind"] == "reg" and r["h"] == "1" and r["id"] in (simp.CELL.uid, simp.CAL_ID)}
    assert set(rows) == {simp.CELL.uid, simp.CAL_ID}
    for id_, p in ((simp.CELL.uid, S.paths(simp.CELL.uid, 1)), (simp.CAL_ID, [simp_out.cal_path(s) for s in S.SEEDS])):
        t = datetime.fromisoformat(rows[id_]["time"]).timestamp()
        assert all(f.stat().st_mtime >= t - 1 for f in p), id_
    res = [r for r in reestr.read() if r["kind"] == "res" and r["id"] in (simp.CELL.uid, simp.CAL_ID) and r["h"] == "1"]
    assert len(res) == 2


def test_dev_part_of_new_series_equals_recorded_dev_series_bitwise():
    st = simp.stats_raw()
    assert st["eq_simple"]["n_missing"] == 0 and st["eq_simple"]["max_rel"] == 0.0 and st["eq_simple"]["n_dev"] > 60000
    assert st["eq_precise"]["max_rel"] == 0.0 and st["params"] == {"precise": 234, "simple": 8}


def test_calibrated_stats_match_kal_table_for_exact_series():
    """Точная с КЛ2 из этого листа = строка KAL_FULL.csv (XGB h1 КЛ2): независимый путь счёта в `kal`."""
    k = pd.read_csv(simp_out.simp.S.ROOT / "docs/otchety/gl3v/KAL/KAL_FULL.csv").query("model == 'XGB' and h == 1 and variant == 'KL2' and window == 'full'").iloc[0]
    c = simp.stats_cal()
    assert abs(c["full"]["a"]["m17"] - k["M17"]) < 5e-7 and c["decision"]["recommended"] in ("простая", "точная")
    assert abs(c["full"]["d1"]["a"] - k["D1"]) < 5e-7


@pytest.mark.parametrize("mod,attr", [(hydr_report, "MD"), (simp_out, "MD"), (fix_ready, "MD")])
def test_report_check_ok_and_substituted_number_caught(mod, attr, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sys, "argv", ["x", "--check"])
    assert mod.main() == 0
    text = getattr(mod, attr).read_text(encoding="utf-8")
    bad = tmp_path / "bad.md"
    old = "0,3702" if mod is simp_out else ("1,0755" if mod is hydr_report else "0,7327")
    assert old in text
    bad.write_text(text.replace(old, "9,9999", 1), encoding="utf-8")
    monkeypatch.setattr(mod, attr, bad)
    assert mod.main() == 1


def test_check_changes_no_file(monkeypatch):
    paths = [hydr_report.MD, simp_out.MD, fix_ready.MD, hydr_report.FEAT]
    before = [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths]
    monkeypatch.setattr(sys, "argv", ["x", "--check"])
    for m in (hydr_report, simp_out, fix_ready):
        m.main()
    assert before == [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths]
