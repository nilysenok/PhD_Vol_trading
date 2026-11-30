"""T3S3: порядок G250 → ABL → S1, S1 — зерно 42 поверх G250 (если принята) или R2, выбор простейшей (43), решение до регистрации и без неё отказано, отчёт, N по своим строкам."""
from __future__ import annotations

import inspect

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t3s3 import chain, fit, report, spec as S


def _dec(monkeypatch, **acc):
    rows = [{"id": k, "accepted": v, "ni": {"loss_pct": 0.0, "upper90_pct": 0.0}, "cfg": {}} for k, v in acc.items()]
    monkeypatch.setattr(chain, "load", lambda: rows)


def _st(monkeypatch, **acc):
    _dec(monkeypatch, **acc)
    return {r["id"]: r["status"] for r in chain.status()}


def test_order_g250_then_abl_then_s1(monkeypatch):
    assert _st(monkeypatch) == {"G250": "к счёту", "ABL": "ждёт решения предыдущего", "S1": "ждёт решения предыдущего"}
    s = _st(monkeypatch, G250=False)
    assert s["G250"] == "не принята" and s["ABL"] == "к счёту" and s["S1"] == "ждёт решения предыдущего" and chain.next_ids() == ["ABL"]
    s = _st(monkeypatch, G250=True, ABL=False)
    assert s["ABL"] == "посчитана (диагностика)" and s["S1"] == "к счёту"


def test_s1_is_seed_42_on_g250_if_accepted_else_on_r2_not_chosen_by_loss(monkeypatch):
    _dec(monkeypatch, G250=True, ABL=False)
    c = chain.cfg_of("S1")
    assert c.seeds == (42,) and (c.n, c.train, c.refit) == (250, "all", 2)
    _dec(monkeypatch, G250=False, ABL=False)
    c = chain.cfg_of("S1")
    assert c.seeds == (42,) and (c.n, c.train, c.refit) == (None, "es", 2)  # поверх R2: ES, три модели якорей
    assert [p.name for p in S.files("S1", "dev", c.seeds)] == ["T3S3.h5.S1.h5.s42.parquet"]  # имя по канону каталога T3: `<id реестра>.h5.s<зерно>`
    assert "loss" not in inspect.getsource(S.cfg_of) and "min(" not in inspect.getsource(S.cfg_of)


def test_candidate_specs_match_card():
    g = S.cfg_of("G250")
    assert (g.n, g.train, g.refit, g.seeds) == (250, "all", 2, (42, 43, 44)) and S.BASE_CFG == fit.Cfg(None, "es", 2, (42, 43, 44))
    assert S.cfg_of("ABL").train == "fit" and S.cfg_of("ABL").n == 250
    assert fit.STATE["hp"] == "common" and fit.STATE["retr"] == 2 and fit.STATE["feat"] is None  # состояние R2 из T3S2


def test_recommended_is_fewest_leaves_of_all_trees_then_inputs_then_models(monkeypatch):
    _dec(monkeypatch, G250=True, ABL=False, S1=True)
    cx = {"B": {"leaves_model": 2300.0, "features": 23, "n_models": 3, "seeds": 3}, "G250": {"leaves_model": 2000.0, "features": 23, "n_models": 3, "seeds": 3},
          "S1": {"leaves_model": 2000.0, "features": 23, "n_models": 3, "seeds": 1}}
    assert chain.recommended(cx) == "S1"  # листья всех деревьев версии: 2000 против 6000
    cx["S1"]["leaves_model"] = 7000.0
    assert chain.recommended(cx) == "G250"
    _dec(monkeypatch, G250=False, ABL=False, S1=False)
    assert chain.recommended(cx) == "B"


def test_models_dedup_by_seed_and_model_year(monkeypatch, tmp_path):
    import json
    monkeypatch.setattr(S, "OUT", tmp_path)
    monkeypatch.setattr(chain, "cfg_of", lambda k: S.cfg_of("G250"))
    for s in (42, 43, 44):
        m = [{"year": y, "model_year": fit.model_year(y, 2), "leaves": 10, "n_trees": 250, "fit_sec": 0.1, "pred_sec_sber": 0.01, "n_fit": 5} for y in range(2017, 2022)]
        S.meta_path("G250", "dev", s).write_text(json.dumps({"models": m}))
    ms = chain.models("G250", ("dev",))
    assert len(ms) == 9 and sorted({m["model_year"] for m in ms}) == [2017, 2019, 2021]  # 3 зерна × 3 якоря, не 15 записей по годам
    monkeypatch.setattr(chain, "models", lambda k, stages=("dev", "add"): ms)
    c = chain.complexity("G250")
    assert (c["leaves_model"], c["leaves_2021"], c["n_models"], c["seeds"], c["trees_mean"]) == (10.0, 10, 3, 3, 250.0)


def test_decide_refused_when_not_due_or_not_registered(monkeypatch, tmp_path):
    _dec(monkeypatch)
    with pytest.raises(SystemExit):
        chain.decide("S1")
    monkeypatch.setattr(S, "DECISIONS", tmp_path / "d.json")
    monkeypatch.setattr(reg, "have", lambda h: set())
    with pytest.raises(SystemExit):
        chain.decide("G250")
    assert not (tmp_path / "d.json").exists()


def test_report_check_catches_substituted_number_and_does_not_write(tmp_path, monkeypatch):
    p = tmp_path / "R.md"
    monkeypatch.setattr(report, "PATH", {"dev": p, "full": p})
    monkeypatch.setattr(report, "build", lambda scope: "М17 full 0.6357 при цели 0.800\n")
    assert report.check("full") == 1 and not p.exists()
    p.write_text("М17 full 0.6357 при цели 0.800\n")
    assert report.check("full") == 0
    p.write_text("М17 full 0.6457 при цели 0.800\n")
    assert report.check("full") == 1 and p.read_text() == "М17 full 0.6457 при цели 0.800\n"
    for a in (["--help"], ["--chek", "dev"], ["--write"], ["--write", "x"]):
        assert report.main(a) == 2


def test_check_mode_mutation_that_writes_is_detected(tmp_path, monkeypatch):
    p = tmp_path / "R.md"
    p.write_text("старое\n")
    monkeypatch.setattr(report, "PATH", {"dev": p, "full": p})
    monkeypatch.setattr(report, "build", lambda scope: "новое\n")
    st0 = (p.read_text(), p.stat().st_mtime_ns)
    assert report.main(["--check", "dev"]) == 1 and (p.read_text(), p.stat().st_mtime_ns) == st0
    p.write_text(report.build("dev"))  # мутант: --check пишет
    assert (p.read_text(), p.stat().st_mtime_ns) != st0


def test_counts_use_only_own_cycle_rows(monkeypatch):
    rows = [{"id": "T3S3.h5.G250", "kind": "reg"}, {"id": "T3S3.h5.G250", "kind": "res"}, {"id": "T3S2.R2", "kind": "reg"}, {"id": "T2S3.D6", "kind": "reg"}]
    monkeypatch.setattr(reestr, "read", lambda *a, **k: rows)
    assert report.counts() == (1, 1)
