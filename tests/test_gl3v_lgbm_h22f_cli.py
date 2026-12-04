"""Лист В4-H22F: граница цели «≤» (известный ответ ворот), CLI (неизвестный флаг — отказ без записи), формат строки VOROTA.csv."""
from __future__ import annotations

import numpy as np

import test_gl3v_lgbm_h22f_world as TW
from models_v2.gl3v.lgbm_h22f import __main__ as cli, frame, results, run, vorota
from models_v2.gl3v.lgbm_h22f import window as W


def test_goal_boundary_exactly_goal_passes_and_less_than_mutant_is_caught():
    def ok(f):
        return f(W.GOAL) and not f(float(np.nextafter(W.GOAL, 1.0))) and f(0.7)
    assert ok(run.passed)
    assert not ok(lambda q: q < W.GOAL), "MUTANT-CAUGHT: «<» вместо «≤»"
    assert not ok(lambda q: round(q, 3) <= W.GOAL)
    print("MUTANT-CAUGHT: «<» вместо «≤» в границе цели")


def test_goal_boundary_in_pipeline(monkeypatch):
    root, _ = TW.shared()
    D = frame.build(root, W.FULL)
    S3 = run.stages_of(D)["S3"]
    q = run.m17_of(D, S3)
    for goal, status in ((q, "пройдены"), (float(np.nextafter(q, 0.0)), "не пройдены")):
        monkeypatch.setattr(W, "GOAL", goal)
        assert results.collect(D, S3, np.ones(len(D), bool), "s", "t", 0.0, "0")["status"] == status


def test_cli_unknown_flag_refused_without_any_write(tmp_path, capsys):
    paths = TW.paths_in(tmp_path, tmp_path / "ref")
    for a in (["--gate", "--bogus"], ["--full"], [], ["--gate"], ["--sha", "--check"], ["--data-root"]):
        assert cli.main(a, paths) == 2
    assert not list(tmp_path.iterdir())
    assert "отказ" in capsys.readouterr().out


def test_vorota_row_last_wins_and_bad_header_is_refused(tmp_path):
    p = tmp_path / "V.csv"
    p.write_text("candidate,status,code_sha256,date,note\nH22-2.S3,разрешено,aa,d,\nH1-5.VOL,разрешено,bb,d,\nH22-2.S3,запрещено,cc,d,\n", encoding="utf-8")
    assert vorota.last_row(p)["status"] == "запрещено" and vorota.last_row(p, "H1-5.VOL")["code_sha256"] == "bb"
    p.write_text("a,b\n1,2\n", encoding="utf-8")
    assert vorota.last_row(p) is None and vorota.last_row(tmp_path / "нет.csv") is None
