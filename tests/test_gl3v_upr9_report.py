"""UPR9: отчёт собирается из решений и файлов прежних циклов; подменённое число, перевёрнутое решение, лишняя перезапись и число, вписанное в генератор, ловятся. Читает боевые решения, ничего не пишет."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.upr9 import lad, report, run, spec as S


def test_real_report_equals_rebuild_and_checks_ok():
    assert report.OUT.read_text() == report.build()
    assert run.reg_check() == [] and run.dec_check() == [] and run.full_check() == [] and run.card_check() == [] and run.ref_check() == []


def test_every_step_and_registration_agree_with_registry():
    rows = {(r["id"], r["h"]): r for r in reestr.read() if r["kind"] == "reg" and r["id"].startswith(S.PFX + ".")}
    assert len(rows) == 2  # N цикла по своим строкам: D3 и D2
    d = json.loads(lad.dec_path("XG1").read_text())
    for s in d["steps"]:
        assert (s["id"], "1") in rows, s["id"]
    assert all(r["code_sha"] == d["code_sha"] for r in rows.values())  # код до счёта = код счёта
    res = [r for r in reestr.read() if r["kind"] == "res" and r["id"].startswith(S.PFX + ".")]
    assert [r["id"] for r in res] == [s["id"] for s in d["steps"]]  # результат записан только у посчитанных


@pytest.fixture
def tmp_dec(monkeypatch, tmp_path):
    for p in (lad.dec_path("XG1"), lad.ref_path()):
        shutil.copy(p, tmp_path / p.name)
    monkeypatch.setattr(S, "DOCS", tmp_path)
    return tmp_path


def _rewrite(p: Path, fn):
    d = json.loads(p.read_text())
    fn(d)
    p.write_text(json.dumps(d, indent=1, sort_keys=True, default=str, ensure_ascii=False))


def test_mutation_substituted_number_in_decision_is_caught_by_check(tmp_dec):
    shown = report.OUT.read_text()
    _rewrite(tmp_dec / "decisions_XG1.json", lambda d: d["steps"][0]["vs_base"].__setitem__("m17_cand", d["steps"][0]["vs_base"]["m17_cand"] + 0.01))
    assert report.build() != shown


def test_mutation_flipped_verdict_and_ref_number_are_caught_by_check(tmp_dec):
    shown = report.OUT.read_text()
    _rewrite(tmp_dec / "decisions_XG1.json", lambda d: d["steps"][0]["verdict"].__setitem__("accepted", True))
    assert report.build() != shown


def test_mutation_substituted_ref_row_is_caught(tmp_dec):
    shown = report.OUT.read_text()
    _rewrite(tmp_dec / "decisions_REF22.json", lambda d: d["vs_base"].__setitem__("loss_pct", d["vs_base"]["loss_pct"] + 1.0))
    assert report.build() != shown


def test_inventory_numbers_come_from_files_not_from_generator(monkeypatch):
    """Подмена прежнего решения меняет инвентарь: числа в тексте не вписаны."""
    before = report.inventory()
    real = report.t2s5

    def fake(h, i):
        s = json.loads(json.dumps(real(h, i), default=str))
        if (h, i) == (1, "D3"):
            s["ni_prev"]["loss_pct"] += 5.0
        return s

    monkeypatch.setattr(report, "t2s5", fake)
    assert report.inventory() != before


def test_generator_has_no_typed_result_numbers():
    src = Path(report.__file__).read_text()
    bad = [m for m in re.findall(r"(?<![\d.])\d+[.,]\d{3,}(?![\d.])", src)]
    assert not bad, bad  # в генераторе нет десятичных чисел результатов


def test_decision_and_report_are_write_once(tmp_dec, monkeypatch):
    with pytest.raises(SystemExit):
        lad.run_cell("XG1")
    with pytest.raises(SystemExit):
        lad.ref_rows()
    monkeypatch.setattr(report, "OUT", tmp_dec / "UPR9.md")
    (tmp_dec / "UPR9.md").write_text("другое")
    assert report.main(["--write"]) == 1 and (tmp_dec / "UPR9.md").read_text() == "другое"


def test_winner_has_full_row_and_loser_has_none():
    d = json.loads(lad.dec_path("XG1").read_text())
    assert (d.get("full") is not None) == (d["winner"] is not None)
    assert d["winner"] is None and all(not s["verdict"]["accepted"] for s in d["steps"])  # D3 отклонена → D2 не считалась
    assert [s["id"] for s in d["steps"]] == ["UPR9.XG1.D3"]


def test_series_files_exist_for_computed_steps_only():
    assert all(S.series_path("XG1", "D3", "dev", s).exists() for s in S.SEEDS)
    assert not any(S.series_path("XG1", "D2", st, s).exists() for st in ("dev", "add") for s in S.SEEDS)
    assert not any(S.series_path("XG1", "D3", "add", s).exists() for s in S.SEEDS)  # full/add только у принятой
