"""UPR11: отчёт и ряды выбранных ступеней против решений. Мутанты: подменённое число в отчёте, решение, не пересчитывающееся из записанных чисел, ряд, расходящийся с пересчётом движка."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.upr11 import harj, lad, report, run, series, spec as S
from models_v2.gl3v.upr8 import evalr as E


def test_report_equals_rebuild_from_decisions():
    assert report.OUT.exists() and report.OUT.read_text() == report.build() and report.main(["--check"]) == 0


def test_mutation_substituted_number_in_report_is_caught(tmp_path, monkeypatch):
    txt = report.OUT.read_text()
    m17 = f"{json.loads(lad.dec_path('HJ1').read_text())['full'][json.loads(lad.dec_path('HJ1').read_text())['choice']['winner']]['m17_cand']:.4f}"
    assert m17 in txt
    p = tmp_path / "UPR11.md"
    p.write_text(txt.replace(m17, "0.3704", 1))
    monkeypatch.setattr(report, "OUT", p)
    assert report.main(["--check"]) == 1


def test_decision_checks_pass_on_real_files():
    assert run.dec_check() == [] and run.choice_check() == [] and run.card_check() == [] and run.reg_check() == []


def test_mutation_tampered_verdict_is_caught(tmp_path, monkeypatch):
    for c in S.CELLS:
        shutil.copy(lad.dec_path(c), tmp_path / lad.dec_path(c).name)
    monkeypatch.setattr(S, "DOCS", tmp_path)
    p = lad.dec_path("HJ5")
    d = json.loads(p.read_text())
    bad = next(s for s in d["steps"] if not s["verdict"]["passed"])
    bad["verdict"] = {"passed": True, "why": []}  # отклонённая ступень объявлена допущенной
    p.write_text(json.dumps(d))
    assert any(bad["id"] in b for b in run.dec_check())


def test_mutation_full_for_wrong_step_is_caught(tmp_path, monkeypatch):
    """Мутант: full записан у ступени, которой не было в проверке, — проверка выбора это видит."""
    for c in S.CELLS:
        shutil.copy(lad.dec_path(c), tmp_path / lad.dec_path(c).name)
    monkeypatch.setattr(S, "DOCS", tmp_path)
    p = lad.dec_path("HJ1")
    d = json.loads(p.read_text())
    d["full"]["UPR11.HJ1.DW"] = {"m17_cand": 0.1}
    p.write_text(json.dumps(d))
    assert any("full записан не у тех" in b for b in run.choice_check())


@pytest.mark.parametrize("cell", ["HJ1", "HJ5"])
def test_selected_series_equal_engine_recomputation_bitwise_and_names_carry_window(cell):
    d = json.loads(lad.dec_path(cell).read_text())
    w = d["choice"]["winner"]
    assert w, "ожидается выбранная ступень"
    st, k = next(s for s in d["steps"] if s["id"] == w), w.split(".")[-1]
    cfg, h = S.cfg_of(cell, st["steps"]), S.cell_h(cell)
    for stage in ("dev", "full"):
        p = S.series_path(cell, k, stage)
        assert f".{stage}." in p.name and p.exists()
        meta = json.loads(p.with_suffix(".json").read_text())
        assert meta["files_by_window"][stage] == p.name and meta["cfg"]["jump"] is True and meta["id"] == w
        raw = harj.series_of(cfg, stage)
        fin = lad.kl_pick(raw, h, S.kls_of(cfg))[2] if stage == "dev" else E.kl_of_full(cell, raw, st["kl"])[0]
        saved = pd.read_parquet(p)
        assert len(saved) == len(fin) and np.array_equal(saved["f"].to_numpy(), fin["f"].to_numpy())
    assert run.main(["--series-check"]) == 0 and series.check(cell) == []


def test_dev_series_contains_no_target_after_2021():
    for cell in S.CELLS:
        w = json.loads(lad.dec_path(cell).read_text())["choice"]["winner"]
        fr = pd.read_parquet(S.series_path(cell, w.split(".")[-1], "dev"))
        assert pd.to_datetime(fr["tp"]).max() <= pd.Timestamp("2021-12-31")


def test_registry_has_only_own_rows_counted_and_all_results_after_registration():
    from models_v2.gl3v.common import reestr
    rows = [r for r in reestr.read(S.registry()) if r["id"].startswith("UPR11.")]
    reg = {r["id"]: r["time"] for r in rows if r["kind"] == "reg"}
    res = {r["id"]: r["time"] for r in rows if r["kind"] == "res"}
    assert len(reg) == 16 and set(res) <= set(reg) and all(res[i] >= reg[i] for i in res)
    assert {r["h"] for r in rows} == {"1", "5"}
