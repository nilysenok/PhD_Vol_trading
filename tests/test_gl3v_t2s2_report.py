"""Р5-SIMPXGB: отчёт (подмена числа ловится `--check`, снимок входов, проверка не пишет), сложность (известный ответ), граница Парето, вердикт (42), строка «почему не проще»."""
from __future__ import annotations

import json

import pytest

from models_v2.gl3v.t2s2 import chain, cplx, rep_dev as D, rep_full as F, report, spec as S


def _row(loss, up, dev, state="принята"):
    return {"id": "X", "state": state, "ni": {"loss_pct": loss, "upper90_pct": up, "cond_a": loss <= 0.5, "cond_b": up <= 1.0}, "dev": {"M17": dev}}


def test_verdict_names_failed_condition_and_sign_of_loss_is_kept():
    assert D.verdict(_row(-0.7, -0.1, 0.37)) == "принята (а и б)"
    assert D.verdict(_row(0.6, 0.9, 0.37, "не принята")) == "не принята: (а) потеря > 0,5 %"
    assert D.verdict(_row(0.1, 4.4, 0.37, "не принята")) == "не принята: (б) верхняя граница > 1,0 %"
    v = D.verdict(_row(1.1, 2.0, 0.37, "не принята"))
    assert "(а) потеря" in v and "(б) верхняя" in v  # оба условия


def test_pareto_known_answer_and_mutation_dominance_reversed(monkeypatch):
    dev = {"B": 0.38, "A": 0.378, "C": 0.381, "E": 0.37}
    leaves = {"B": 4000, "A": 800, "C": 5000, "E": 9000}
    monkeypatch.setattr(F, "row_of", lambda k, h: {"dev": {"M17": dev[k]}})
    cx = {k: {"leaves_model": v} for k, v in leaves.items()}
    assert F.pareto(5, ["B", "A", "C", "E"], cx) == {"A", "E"}  # B и C доминируются A; E — точнее всех, но сложнее
    assert F.pareto(5, ["A"], cx) == {"A"}


def test_complexity_known_answer_from_meta_and_models_count(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "OUT", tmp_path)
    md = [{"anchor": 2017 + 2 * i, "seed": s, "trees": t, "leaves": 2 * t} for i in range(3) for s, t in zip(S.SEEDS, (10, 20, 30))]
    (tmp_path / "X_h5.json").write_text(json.dumps({"id": "T2S2.X", "h": 5, "cfg": S.Cfg(5, cols="F4", depth=1, refit=2).__dict__, "models": md}))
    c = cplx.complexity("X", 5)
    assert (c["features"], c["depth"], c["trees_mean"], c["trees_min"], c["trees_max"], c["leaves_model"], c["n_models"]) == (4, 1, 20.0, 10, 30, 40.0, 3)
    assert c["diff"] == ["cols", "depth", "refit"] and c["n_diff"] == 3 and c["components"] == 1


def test_check_catches_substituted_number_and_does_not_write(tmp_path, monkeypatch):
    p = tmp_path / "R.md"
    monkeypatch.setattr(report, "PATH", {"dev": p, "full": p})
    monkeypatch.setattr(report, "build", lambda scope: "М17 full 0.6239 при цели 0.930\n")
    assert report.check("full") == 1 and not p.exists()  # файла нет — расхождение, проверка ничего не создаёт
    p.write_text("М17 full 0.6239 при цели 0.930\n")
    assert report.check("full") == 0
    p.write_text("М17 full 0.6329 при цели 0.930\n")  # подменённое число
    assert report.check("full") == 1
    assert p.read_text() == "М17 full 0.6329 при цели 0.930\n"  # --check не переписал файл


def test_cli_unknown_flag_refuses_without_write(tmp_path, monkeypatch):
    p = tmp_path / "R.md"
    monkeypatch.setattr(report, "PATH", {"dev": p, "full": p})
    for a in (["--help"], ["--chek", "dev"], ["--write"], ["--write", "x"]):
        assert report.main(a) == 2 and not p.exists()


def test_inputs_sha_changes_when_series_file_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "OUT", tmp_path)
    (tmp_path / "F7_h5_s42.parquet").write_bytes(b"a")
    a = report.inputs_sha()
    (tmp_path / "F7_h5_s42.parquet").write_bytes(b"b")  # подмена ряда при том же имени
    assert report.inputs_sha() != a
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "x.log").write_text("l")
    (tmp_path / "F7_h5_s42.parquet").write_bytes(b"a")
    assert report.inputs_sha() == a  # журналы в снимок не входят


def test_why_base_when_nothing_accepted_and_numbers_come_from_rows(monkeypatch):
    assert F.why(5, "B", {}) == ["Ни одна считанная ступень не прошла (42): остаётся база."]
    cx = {"B": {"leaves_model": 4000.0, "features": 8}, "A": {"leaves_model": 800.0, "features": 8}, "Z": {"leaves_model": 300.0, "features": 8}}
    rows = [("DEPTH", dict(_row(-0.7, -0.1, 0.377), id="A")), ("DEPTH", dict(_row(2.5, 3.0, 0.39, "не принята"), id="Z"))]
    monkeypatch.setattr(D, "all_rows", lambda h: rows)
    monkeypatch.setattr(F, "row_of", lambda k, h: chain.base_row(h) if k == "B" else dict(rows[0][1]))
    monkeypatch.setattr(chain, "base_row", lambda h: {"dev": {"M17": 0.38}})
    monkeypatch.setattr(chain, "ladder_status", lambda h, d: [{"id": "A", "state": "принята"}])
    monkeypatch.setattr(chain, "desc_of", lambda k, h: "d")
    t = "\n".join(F.why(5, "A", cx))
    assert "+2.500 %" in t and "+3.000 %" in t and "-0.700 %" in t and "3200 листьев" in t  # знаки и числа — из строк, не из текста
