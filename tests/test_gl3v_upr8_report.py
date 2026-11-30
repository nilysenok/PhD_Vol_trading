"""UPR8: отчёт собирается из решений; подменённое число, перевёрнутое решение и лишняя перезапись ловятся. Читает боевые решения, ничего не пишет."""
from __future__ import annotations

import json
import shutil

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.upr8 import lad, report, run, spec as S


def test_real_report_equals_rebuild_and_checks_ok():
    assert report.OUT.read_text() == report.build()
    assert run.reg_check() == [] and run.dec_check() == [] and run.full_check() == [] and run.card_check() == []


def test_every_dev_row_and_registration_agree_with_registry():
    rows = {(r["id"], r["h"]): r for r in reestr.read() if r["kind"] == "reg" and r["id"].startswith(S.PFX + ".")}
    for c in S.CELLS:
        d = json.loads(lad.dec_path(c).read_text())
        for s in d["steps"]:
            assert (s["id"], str(S.cell_h(c))) in rows, s["id"]
        assert all(r["code_sha"] == d["code_sha"] for k, r in rows.items() if k[0].startswith(f"{S.PFX}.{c}."))  # код до счёта = код счёта


@pytest.fixture
def tmp_dec(monkeypatch, tmp_path):
    for c in S.CELLS:
        shutil.copy(lad.dec_path(c), tmp_path / lad.dec_path(c).name)
    monkeypatch.setattr(S, "DOCS", tmp_path)
    return tmp_path


def test_mutation_substituted_number_in_decision_is_caught_by_check(tmp_dec, monkeypatch):
    shown = report.OUT.read_text()
    p = tmp_dec / "decisions_XG5.json"
    d = json.loads(p.read_text())
    d["steps"][0]["vs_base"]["m17_cand"] += 0.01  # подменённое число
    p.write_text(json.dumps(d, indent=1, sort_keys=True, default=str, ensure_ascii=False))
    assert report.build() != shown


def test_mutation_flipped_verdict_is_caught_by_check(tmp_dec):
    shown = report.OUT.read_text()
    p = tmp_dec / "decisions_LG5.json"
    d = json.loads(p.read_text())
    d["steps"][0]["verdict"]["accepted"] = not d["steps"][0]["verdict"]["accepted"]
    p.write_text(json.dumps(d, indent=1, sort_keys=True, default=str, ensure_ascii=False))
    assert report.build() != shown


def test_decision_and_report_are_write_once(tmp_dec, monkeypatch):
    with pytest.raises(SystemExit):
        lad.run_cell("XG5")
    monkeypatch.setattr(report, "OUT", tmp_dec / "UPR8.md")
    (tmp_dec / "UPR8.md").write_text("другое")
    assert report.main(["--write"]) == 1 and (tmp_dec / "UPR8.md").read_text() == "другое"


def test_winner_has_full_row_and_loser_cells_have_none():
    for c in S.CELLS:
        d = json.loads(lad.dec_path(c).read_text())
        assert (d["full"] is not None) == (d["winner"] is not None)
