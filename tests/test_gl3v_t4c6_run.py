"""Р5-T4C6R: лестница, цепочка, к2, абляции, ворота и запись цикла 6 на синтетике — известный ответ R1, правило «проще», контроль не сохраняет механизм, мутанты. Реестр — только tmp_path.

Синтетика — панели `t4c5.h1syn`, `t4c5.h22_syn` (общий фактор в ошибке). Ступени заменены управляемой подменой `ST.apply`: ступень сдвигает ln F к реализованному ln y на долю α (чем больше α,
тем лучше QLIKE), плацебо — α = 0 (ряд = вход). strict=False — число бумаг ≠ 17. Боевой реестр и реальные данные не читаются.
"""
from __future__ import annotations

import functools
import pickle
from pathlib import Path

import numpy as np
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4 import c1_r1 as R1
from models_v2.gl3v.t4c2 import chan as C2
from models_v2.gl3v.t4c6 import ladder as LD, reg as REG, run as RUN, run_chain as RC, run_full as RF, run_unit as RU
from tests import gl3v_t4c5_run_helpers as W

REAL = reestr.REESTR


@pytest.fixture(autouse=True)
def no_real_registry_writes(monkeypatch):
    reg0, rec0 = reestr.register, reestr.record

    def guard(fn, pos):
        def inner(*a, **k):
            if Path(k.get("path", a[pos] if len(a) > pos else REAL)) == REAL:
                raise AssertionError("тест пишет в боевой реестр")
            return fn(*a, **k)
        return inner

    monkeypatch.setattr(reestr, "register", guard(reg0, 7))
    monkeypatch.setattr(reestr, "record", guard(rec0, 2))


@functools.lru_cache(maxsize=None)
def ctx(h: int):
    return {1: lambda: W.ctx_h1(True), 5: lambda: W.ctx_h5(True), 22: lambda: W.ctx_h22("mid")}[h]()


def fake(monkeypatch, c: dict, alpha: dict, alpha_seed: dict | None = None, log: list | None = None):
    ly = np.log(c["key"]["y"].to_numpy(float))

    def apply(cx, name, lf, seed=None):
        if log is not None:
            log.append((name, np.array(lf, copy=True), seed))
        a = alpha.get(name.split(":")[0], 0.0) if seed is None else (alpha_seed or {}).get(name.split(":")[0], 0.0)
        return np.asarray(lf, float) + a * (ly - np.asarray(lf, float))
    monkeypatch.setattr(RC.ST, "apply", apply)


def row(out, name):
    return next(r for r in out["rows"] if r["name"] == name)


def test_threshold_and_permutations_unchanged():
    assert R1.P_MAX == 0.10 and R1.ADV_MIN == 0.005 and RC.N_PERM == 19


def test_h5_stronger_step_wins_and_placebo_is_not_accepted(monkeypatch):
    c = ctx(5)
    fake(monkeypatch, c, {"RB": 0.6, "RBlin": 0.3, "AG": 0.0, "AG0": 0.0})
    out = RC.ladder(c, strict=False)
    assert out["chain"] == ["RB"] and row(out, "RB")["accepted"] and row(out, "RB")["role"] == "cand" and not row(out, "RBlin")["accepted"]
    assert row(out, "RBp")["role"] == "control" and not row(out, "RBp")["accepted"] and not row(out, "RBp")["pass"]
    assert {r["name"] for r in out["rows"]} == {"RB", "RBlin", "RBp", "AG", "AG0", "AGp"}
    assert row(out, "RB")["ctl"]["RBlin"]["ok"] and row(out, "RB")["ctl"]["RBp"]["ok"]


def test_simple_version_accepted_when_step_is_not_better_than_it(monkeypatch):
    """Правило «проще»: ступень (α = 0,2) хуже простой версии (α = 0,4) — не принята; простая прошла R1 против плацебо — принята."""
    c = ctx(5)
    fake(monkeypatch, c, {"RB": 0.2, "RBlin": 0.4})
    out = RC.ladder(c, strict=False)
    assert out["chain"] == ["RBlin"] and row(out, "RBlin")["accepted"] and row(out, "RBlin")["role"] == "simple"
    assert row(out, "RB")["pass"] is False and not row(out, "RB")["ctl"]["RBlin"]["ok"]


def test_control_equal_to_step_blocks_acceptance_and_is_flagged(monkeypatch):
    """Контроль, побитно равный ступени, — «контроль сохраняет механизм» (класс № 218 (е)): ступень не принята, флаг в записи; принимается простая версия."""
    c = ctx(22)
    fake(monkeypatch, c, {"ZY": 0.5, "ZYpool": 0.3, "CL": 0.5})
    out = RC.ladder(c, strict=False)
    assert row(out, "ZY")["ctl_identical"] == ["CL"] and not row(out, "ZY")["pass"] and "ZY" not in out["chain"]
    assert out["chain"] == ["ZYpool"] or out["chain"] == [], "простая версия — только по R1 против CL"


def test_ladder_second_slot_input_is_output_of_accepted_first_step(monkeypatch):
    c = ctx(1)
    log = []
    fake(monkeypatch, c, {"N1": 0.4, "G2": 0.0}, log=log)
    out = RC.ladder(c, strict=False)
    assert out["chain"] == ["N1"]
    first = next(lf for n, lf, _ in log if n == "N1")
    g2_in = next(lf for n, lf, _ in log if n == "G2")
    assert np.array_equal(first, c["b0"]) and not np.array_equal(g2_in, c["b0"]), "вход G2 — выход N1, а не B0"
    assert np.array_equal(RC.chain_run(c, ["N1"]), out["final"])


def test_nothing_accepted_f_equals_b0_and_no_c2_abl(monkeypatch):
    c = ctx(1)
    fake(monkeypatch, c, {})
    u = RU.compute(c, strict=False, with_c2=True)
    assert u["chain"] == [] and np.array_equal(u["series"]["F"], c["b0"]) and u["c2"] is None and u["abl"] == [] and u["diag"] == []
    assert LD.full_ids(1, u["chain"]) == []


def test_c2k_known_answer_and_none_without_permutable_step(monkeypatch):
    c = ctx(1)
    fake(monkeypatch, c, {"N1": 0.5, "G2": 0.0}, alpha_seed={})            # перестановка разрушает связь: α = 0
    f = RU.FN.scores(c["key"], RC.chain_run(c, ["N1"]), False)
    k2 = RC.c2k(c, ["N1"], f, strict=False)
    assert len(k2["m17_perm"]) == 19 and k2["n_le"] == 0 and k2["p"] == pytest.approx(1 / 20)
    fake(monkeypatch, c, {"N1": 0.5}, alpha_seed={"N1": 0.5})              # к2 «сохраняет механизм»: p = 1
    assert RC.c2k(c, ["N1"], f, strict=False)["p"] == pytest.approx(1.0)
    assert RC.c2k(ctx(22), ["ZY"], f, strict=False) is None and RC.c2k(ctx(22), ["ZYpool"], f, strict=False) is None, "уровень не переставляется"
    fake(monkeypatch, ctx(22), {"ZY": 0.3, "SB": 0.3})
    assert RC.c2k(ctx(22), ["ZY", "SB"], f, strict=False) is not None


def test_ablation_drops_each_accepted_step_and_f_is_chain(monkeypatch):
    c = ctx(1)
    fake(monkeypatch, c, {"N1": 0.4, "G2": 0.2})
    u = RU.compute(c, strict=False, with_c2=False)
    assert u["chain"] == ["N1", "G2"] and [a["dropped"] for a in u["abl"]] == ["N1", "G2"]
    assert all(a["delta_pct"] > 0 for a in u["abl"]), "без ступени хуже F"
    assert u["scores"]["F"]["m17"] < u["scores"]["B0"]["m17"]
    ids = set(RU.record_values(u))
    assert {"B0", "F", "F.abl1", "F.abl2", "N1", "N1p", "G2", "G2p", "C1k"} <= ids and ids <= set(LD.ids(1))
    assert {"F.ablD1"} <= set(u["diag"])


def test_diag_ablations_h5_only_with_rb_accepted(monkeypatch):
    c = ctx(5)
    fake(monkeypatch, c, {"RB": 0.5})
    log = []
    fake(monkeypatch, c, {"RB": 0.5}, log=log)
    assert set(RC.diag_series(c, ["RB"])) == {"F.ablRB67", "F.ablRB3"} and RC.diag_series(c, ["RBlin"]) == {} and RC.diag_series(c, []) == {}
    assert {n for n, _, _ in log} == {"RB:no67", "RB:no3"}, "справочные абляции — те же ступени без признаков"


def test_gate_refuses_unregistered_and_changed_code(tmp_path, monkeypatch):
    p = tmp_path / "R.csv"
    with pytest.raises(C2.NotFrozen):
        RUN.gate_ids(22, LD.registered(22), p)
    REG.register(path=p, dry=False)
    RUN.gate_ids(22, LD.registered(22), p)
    monkeypatch.setattr(REG, "code_sha", lambda: "изменён")
    with pytest.raises(C2.NotFrozen):
        RUN.gate_ids(22, LD.registered(22), p)


def test_run_unit_refuses_before_compute_when_unregistered_and_writes_results_once(tmp_path, monkeypatch):
    p, calls = tmp_path / "R.csv", []
    monkeypatch.setattr(RUN, "OUT", tmp_path)
    monkeypatch.setattr(RUN.RI, "load", lambda h, scope="dev": ctx(h))
    fake(monkeypatch, ctx(1), {"N1": 0.4})
    orig = RU.compute
    monkeypatch.setattr(RUN.RU, "compute", lambda cx, **k: calls.append(1) or orig(cx, strict=False, with_c2=False))
    with pytest.raises(C2.NotFrozen):
        RUN.run_unit(1, p)
    assert not calls and not RUN.unit_path(1).exists(), "счёт до регистрации"
    REG.register(path=p, dry=False)
    u = RUN.run_unit(1, p)
    res = {r["id"] for r in reestr.read(p) if r["kind"] == "res"}
    assert u["chain"] == ["N1"] and {"T4C6H1.B0", "T4C6H1.N1", "T4C6H1.F", "T4C6H1.F.abl1"} <= res and all(i.startswith("T4C6H1.") for i in res)
    with pytest.raises(FileExistsError):
        RUN.run_unit(1, p)
    assert RUN.record(RU.record_values(u), 1, LD.PREFIX[1], path=p) == 0, "повторная запись дописала строки"


def test_full_only_for_accepted_gate_and_no_overwrite(tmp_path, monkeypatch):
    p = tmp_path / "R.csv"
    monkeypatch.setattr(RUN, "OUT", tmp_path)
    u0 = {"chain": []}
    pickle.dump(u0, open(RUN.unit_path(22), "wb"))
    with pytest.raises(C2.NotFrozen, match="ничего не принято"):
        RUN.run_full(22, p)
    pickle.dump({"chain": ["ZY"]}, open(RUN.unit_path(5), "wb"))
    pickle.dump({"chain": ["RB"]}, open(RUN.unit_path(1), "wb"))
    with pytest.raises(C2.NotFrozen, match="не зарегистрировано"):
        RUN.run_full(5, p)
    ids = lambda ch: {i for i, _ in REG.register_full(1, ch, path=p, dry=False)}  # noqa: E731
    REG.register(path=p, dry=False)
    assert ids(["N1"]) == {"T4C6H1.F.full", "T4C6H1.C1k.full", "T4C6H1.C2k.full", "T4C6H1.F.abl1.full"}
    out = {"h": 1, "scale": "O", "chain": ["N1"], "series": {}, "scores": {k: {"m17": 1.0, "d1": 2.0} for k in ("F", "C1k", "F.abl1")}, "c2": None, "n_rows": 1}
    monkeypatch.setattr(RUN.RF, "compute", lambda cx, ch: out)
    monkeypatch.setattr(RUN.RI, "load", lambda h, scope="dev": None)
    pickle.dump({"chain": ["N1"]}, open(RUN.unit_path(1), "wb"))
    RUN.run_full(1, p)
    done = {r["id"] for r in reestr.read(p) if r["kind"] == "res"}
    assert done == {"T4C6H1.F.full", "T4C6H1.C1k.full", "T4C6H1.F.abl1.full"}, "C2k не записан: к2 не определён"
    with pytest.raises(FileExistsError):
        RUN.run_full(1, p)


def test_full_record_values_cover_chain_c1k_c2k():
    sc = {k: {"m17": 1.0, "d1": 3.0} for k in ("F", "C1k", "F.abl1", "F.abl2")}
    u = {"chain": ["RB", "AG"], "scores": sc, "c2": {"d1_perm": [2.0, 4.0]}}
    assert RF.record_values(u) == {"F": 3.0, "C1k": 3.0, "F.abl1": 3.0, "F.abl2": 3.0, "C2k": 3.0}


def test_cli_unknown_argument_refused():
    for a in (["gate"], ["unit", "7"], ["bogus", "1"], ["unit", "1", "--x"], ["--help"]):
        with pytest.raises(SystemExit):
            RUN.main(a)
