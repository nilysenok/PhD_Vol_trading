"""UPR10: отчёт собирается из решений; подменённое число, перевёрнутое решение и лишняя перезапись ловятся; ряды принятой ступени на диске с именами окон. Читает боевые решения, ничего не пишет."""
from __future__ import annotations

import json
import shutil

import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.upr10 import lad, report, run, spec as S


def test_real_report_equals_rebuild_and_checks_ok():
    assert report.OUT.read_text() == report.build()
    assert run.reg_check() == [] and run.dec_check() == [] and run.full_check() == [] and run.card_check() == [] and run.series_check() == []


def test_every_dev_row_and_registration_agree_with_registry():
    rows = {(r["id"], r["h"]): r for r in reestr.read() if r["kind"] == "reg" and r["id"].startswith(S.PFX + ".")}
    res = {(r["id"], r["h"]) for r in reestr.read() if r["kind"] == "res" and r["id"].startswith(S.PFX + ".")}
    for c in S.CELLS:
        d = json.loads(lad.dec_path(c).read_text())
        for s in d["steps"]:
            assert (s["id"], str(S.cell_h(c))) in rows and (s["id"], str(S.cell_h(c))) in res, s["id"]
        assert all(r["code_sha"] == d["code_sha"] for k, r in rows.items() if k[0].startswith(f"{S.PFX}.{c}."))  # код до счёта = код счёта
    assert len(rows) == 16  # N по своим строкам: 2 клетки × (6 ступеней + 2 места сочетаний)


@pytest.fixture
def tmp_dec(monkeypatch, tmp_path):
    for c in S.CELLS:
        shutil.copy(lad.dec_path(c), tmp_path / lad.dec_path(c).name)
    monkeypatch.setattr(S, "DOCS", tmp_path)
    return tmp_path


def _edit(tmp_dec, cell, fn):
    p = tmp_dec / f"decisions_{cell}.json"
    d = json.loads(p.read_text())
    fn(d)
    p.write_text(json.dumps(d, indent=1, sort_keys=True, default=str, ensure_ascii=False))


def test_mutation_substituted_number_in_decision_is_caught_by_check(tmp_dec):
    shown = report.OUT.read_text()
    _edit(tmp_dec, "LG22", lambda d: d["steps"][1]["vs_base"].__setitem__("m17_cand", d["steps"][1]["vs_base"]["m17_cand"] + 0.01))
    assert report.build() != shown


def test_mutation_flipped_verdict_is_caught_by_check(tmp_dec):
    shown = report.OUT.read_text()
    _edit(tmp_dec, "LG1", lambda d: d["steps"][0]["verdict"].__setitem__("accepted", not d["steps"][0]["verdict"]["accepted"]))
    assert report.build() != shown


def test_decision_and_report_are_write_once(tmp_dec, monkeypatch):
    with pytest.raises(SystemExit):
        lad.run_cell("LG22")
    monkeypatch.setattr(report, "OUT", tmp_dec / "UPR10.md")
    (tmp_dec / "UPR10.md").write_text("другое")
    assert report.main(["--write"]) == 1 and (tmp_dec / "UPR10.md").read_text() == "другое"


def test_winner_has_full_row_and_loser_cells_have_none():
    for c in S.CELLS:
        d = json.loads(lad.dec_path(c).read_text())
        assert (d["full"] is not None) == (d["winner"] is not None)
        assert all(len(s["cfg"]["seeds"]) == 3 for s in d["steps"])


def test_accepted_series_on_disk_have_window_names_and_dev_rows_equal_in_full():
    for c in S.CELLS:
        d = json.loads(lad.dec_path(c).read_text())
        if not d["winner"]:
            continue
        k = d["winner"].split(".")[-1]
        for s in S.SEEDS:
            dev, full = pd.read_parquet(S.series_path(c, k, "dev", s)), pd.read_parquet(S.series_path(c, k, "full", s))
            assert ".dev." in S.series_path(c, k, "dev", s).name and ".full." in S.series_path(c, k, "full", s).name
            assert dev["date"].dt.year.max() == 2021 and full["date"].dt.year.max() == 2025
            m = dev.merge(full, on=["date", "ticker"], suffixes=("", "_f"))
            assert len(m) == len(dev) and (m["f"].to_numpy() == m["f_f"].to_numpy()).all()  # окно dev внутри full совпадает с рядом dev побитно
        av = pd.read_parquet(S.av_path(c, k, "full"))
        assert av["date"].dt.year.max() == 2025 and (av["f"] > 0).all()


def test_reg_check_catches_series_older_than_registration(monkeypatch):
    allrows = reestr.read()
    mine = lambda r: r["kind"] == "reg" and r["id"].startswith(S.PFX + ".LG22.")
    patched = [r for r in allrows if not mine(r)] + [{**r, "time": "2099-01-01T00:00:00"} for r in allrows if mine(r)]
    monkeypatch.setattr(reestr, "read", lambda *a, **k: patched)
    assert any("раньше регистрации" in m for m in run.reg_check())
