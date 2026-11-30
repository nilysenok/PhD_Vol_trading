"""T3S4: лестницы FEAT и TREES (50), сочетание K_m, S1 поверх вершины, GF250 — по готовому ряду ABL (вход), спецификации ступеней по карточке, простейшая по (43)."""
from __future__ import annotations

from dataclasses import asdict, replace

import pytest

from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.t2s5 import lad
from models_v2.gl3v.t3s4 import fit, spec as S


def case(tmp_path):
    return replace(S.C, decisions=tmp_path / "d.json")


def put(C, **acc):
    for k, v in acc.items():
        a, loss = v if isinstance(v, tuple) else (v, 0.0)
        cfg = C.cfg_of(k) if k in C.cand else (lad.cfg_of(C, k) if k.startswith("K") else C.base_cfg)
        reg.save_decision(C.decisions, {"id": k, "accepted": a, "ni": {"loss_pct": loss, "upper90_pct": loss}, "cfg": asdict(cfg)})


def st(C):
    return {r["id"]: r["status"] for r in lad.status(C)}


def test_start_due_steps_and_independent_ladders(tmp_path):
    C = case(tmp_path)
    assert lad.next_ids(C) == ["F20", "GF250"]
    put(C, F20=True, F19=False)
    s = st(C)
    assert s["F17"] == "после остановки не считался" and s["F12"] == "после остановки не считался" and s["GF250"] == "к счёту" and s["GF150"] == "ждёт решения предыдущего"


def test_specs_change_one_ladder_dimension_and_match_card():
    b = S.BASE_CFG
    assert (b.n, b.train, b.refit, b.cols, b.seeds) == (None, "es", 2, "ALL", (42, 43, 44))
    for k, (dim, _, ch) in S.CAND.items():
        diff = [f for f in b.__dict__ if getattr(S.C.cfg_of(k), f) != getattr(b, f)]
        assert set(diff) == set(ch), (k, diff)
    assert [S.C.cfg_of(k).cols for k in ("F20", "F19", "F17", "F15", "F12")] == ["F20", "F19", "F17", "F15", "F12"]
    assert [(S.C.cfg_of(k).n, S.C.cfg_of(k).train) for k in ("GF250", "GF150", "GF100")] == [(250, "fit"), (150, "fit"), (100, "fit")]
    assert [fit.n_inputs(S.C.cfg_of(k)) for k in ("F20", "F19", "F17", "F15", "F12")] == [20, 19, 17, 15, 12]


def test_gf250_is_decided_on_ready_abl_series_not_computed(tmp_path):
    """GF250 — вход (готовый ряд ABL): расчёт отказывает, ключ ряда включает sha ABL (смена ряда меняет ключ)."""
    from models_v2.gl3v.t2s5 import cli
    C = case(tmp_path)
    assert [p.name for p in C.files("GF250", "dev")] == [f"T3S3.h5.ABL.h5.s{s}.parquet" for s in (42, 43, 44)]
    with pytest.raises(SystemExit, match="готов"):
        cli.run_case(C, ["compute", "GF250"], fit, lambda C: 0)
    c = C.cfg_of("GF250")
    assert C.params_sha("GF250", c) != replace(C, reuse={}).params_sha("GF250", c)
    assert replace(S.C.cfg_of("GF250"), seeds=(42, 43, 44)) == replace(S.BASE_CFG, n=250, train="fit")  # спецификация = ABL (250 деревьев, обучение без блока ES)


def test_combo_s1_rules(tmp_path):
    C = case(tmp_path)
    put(C, F20=(True, 0.1), F19=(True, 0.2), F17=(False, 2.0), GF250=(True, 0.4), GF150=(False, 3.0))
    assert lad.tips(C, lad.dec(C)) == {"FEAT": "F19", "TREES": "GF250"}
    c = lad.cfg_of(C, "K2")
    assert (c.cols, c.n, c.train) == ("F19", 250, "fit") and lad.next_combo(C, lad.dec(C))["id"] == "K2"
    put(C, K2=False)
    assert lad.next_combo(C, lad.dec(C)) is None and st(C)["S1"] == "к счёту"
    D = replace(S.C, decisions=tmp_path / "d2.json")
    put(D, F20=False, GF250=False)
    assert lad.cfg_of(D, "S1").seeds == (42,) and lad.cfg_of(D, "S1").cols == "ALL" and lad.cfg_of(D, "S1").n is None  # нет принятых: от базы R2


def test_seed_is_declared_42_not_chosen_by_loss():
    assert S.C.seed_cfg(S.BASE_CFG).seeds == (42,) and S.C.rec_seeds_n == 1


def test_recommended_by_leaves_inputs_models(tmp_path):
    C = case(tmp_path)
    put(C, F20=True, F19=True, GF250=True)
    cx = {"REC": {"leaves_model": 2000.0, "features": 23, "n_models": 15, "seeds": 1}, "F20": {"leaves_model": 2000.0, "features": 20, "n_models": 15, "seeds": 3},
          "F19": {"leaves_model": 2000.0, "features": 19, "n_models": 15, "seeds": 3}, "GF250": {"leaves_model": 1900.0, "features": 23, "n_models": 15, "seeds": 3}}
    assert lad.recommended(C, cx) == "REC"  # одно зерно у действующей рекомендованной втрое сокращает листья всех деревьев версии
    cx["REC"]["seeds"] = 3
    assert lad.recommended(C, cx) == "GF250"
    cx["GF250"]["leaves_model"] = 2000.0
    assert lad.recommended(C, cx) == "F19"
