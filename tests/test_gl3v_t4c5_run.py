"""Р5-T4C5R: ворота «регистрация до счёта», запись единицы один раз, результаты в реестр, full только принятым, отказы. Всё в tmp_path: боевой реестр и `data/regen` не трогаются, реальные ряды не читаются.

Синтетический контекст подменяет `run_in.load`; проверка (24) подменена (реальных данных нет). Мутант «ворота сняты» показывает, что тест отказа действует.
"""
import pickle

import numpy as np
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c2 import chan as C2
from models_v2.gl3v.t4c5 import ladder as LD, reg as REG, run as RUN, run_chain as RC, run_full as RF, run_in as RI, run_unit as RU
from tests import gl3v_t4c5_run_helpers as W
from tests.test_gl3v_t4c5_run_lam import bad, good

H = 1
RU_COMPUTE = RU.compute  # оригинал до подмен фикстурой


@pytest.fixture()
def env(tmp_path, monkeypatch):
    p = tmp_path / "R.csv"
    monkeypatch.setattr(RUN, "OUT", tmp_path / "out")
    orig = RU.compute
    monkeypatch.setattr(RU, "compute", lambda ctx, **kw: orig(ctx, strict=False, check=good))
    monkeypatch.setattr(RI, "load", lambda h, scope="dev": {**W.ctx_h1(True), "scope": scope})
    monkeypatch.setattr(RC, "score", lambda ctx, lf, strict=True: RC.FN.scores(ctx["key"], lf, False))
    return p


def res(p):
    return {(r["id"], r["h"]): r for r in reestr.read(p) if r["kind"] == "res"}


def test_unit_without_registration_is_refused_before_any_compute_or_write(env, monkeypatch, tmp_path):
    monkeypatch.setattr(RI, "load", lambda *a, **k: pytest.fail("счёт начался до ворот"))
    with pytest.raises(C2.NotFrozen, match="не зарегистрировано до расчёта"):
        RUN.run_unit(H, env)
    assert not (tmp_path / "out").exists() and not env.exists()


def test_mutation_gate_removed_lets_the_computation_start(env, monkeypatch):
    """Мутант: ворота сняты — счёт стартует без регистрации (тест выше обязан его поймать)."""
    monkeypatch.setattr(RUN, "gate", lambda *a, **k: None)
    with pytest.raises(AssertionError):
        monkeypatch.setattr(RI, "load", lambda *a, **k: (_ for _ in ()).throw(AssertionError("счёт начался")))
        RUN.run_unit(H, env)


def test_unit_after_registration_writes_once_records_and_refuses_repeat(env):
    REG.register(path=env, dry=False)
    u = RUN.run_unit(H, env)
    assert RUN.unit_path(H).exists() and u["chain"] == ["M1"]
    got = {i for i, h in res(env) if h == str(H)}
    assert got == {LD.PREFIX[H] + i for i in RU.record_values(u)} and all(i.startswith("T4C5H1.") for i in got) and len(got) >= 12
    assert not any(h != str(H) for _, h in res(env)), "записаны только пары своего h"
    with pytest.raises(FileExistsError):
        RUN.run_unit(H, env)
    assert len(res(env)) == len(got), "повторный запуск ничего не дописал"
    assert RUN.record(RU.record_values(u), H, LD.PREFIX[H], path=env) == 0, "record идемпотентен"


def test_gate_refuses_when_code_or_params_changed_after_registration(env, monkeypatch):
    REG.register(path=env, dry=False)
    monkeypatch.setattr(REG, "code_sha", lambda: "x" * 64)
    with pytest.raises(C2.NotFrozen, match="изменены после регистрации"):
        RUN.run_unit(H, env)
    assert not RUN.unit_path(H).exists()


def test_full_only_for_accepted_and_registered_before_calculation(env, tmp_path):
    REG.register(path=env, dry=False)
    RUN.run_unit(H, env)
    with open(RUN.unit_path(H), "rb") as f:
        d = pickle.load(f)
    with pytest.raises(C2.NotFrozen, match="не зарегистрировано до расчёта"):
        RUN.run_full(H, env)
    REG.register_full(H, d["chain"], d["lam"]["B0"], d["lam"]["F"], path=env, dry=False)
    u = RUN.run_full(H, env)
    want = LD.full_ids(H, d["chain"], d["lam"]["B0"], d["lam"]["F"])
    assert {i for i, h in res(env) if i.endswith(".full")} == set(want) and u["window"] == "full" and u["chain"] == ["M1"]
    with pytest.raises(FileExistsError):
        RUN.run_full(H, env)


def test_full_refused_when_nothing_accepted(env, monkeypatch):
    REG.register(path=env, dry=False)
    c0 = W.ctx_h1(False)
    monkeypatch.setattr(RI, "load", lambda h, scope="dev": {**c0, "scope": scope})
    monkeypatch.setattr(RU, "compute", lambda ctx, **kw: RU_COMPUTE(ctx, strict=False, check=bad))
    RUN.run_unit(H, env)
    with open(RUN.unit_path(H), "rb") as f:
        d = pickle.load(f)
    assert d["chain"] == [] and d["lam"] == {"B0": None, "F": None} and LD.full_ids(H, [], None, None) == []
    with pytest.raises(C2.NotFrozen, match="ничего не принято"):
        RUN.run_full(H, env)
    assert not RUN.full_path(H).exists() and not any(i.endswith(".full") for i, _ in res(env))


def test_full_values_use_only_registered_ids_and_c1k_when_chain_only(monkeypatch):
    monkeypatch.setattr(RC, "score", lambda c, lf, strict=True: RC.FN.scores(c["key"], lf, False))
    u = RF.compute({**W.ctx_h1(True), "scope": "full"}, ["M1"], {"B0": None, "F": None})
    assert set(RF.record_values(u)) == {"F", "C1k", "F.abl1", "C2k"} and u["c2"] is not None
    assert LD.full_ids(H, ["M1"], None, None) == [f"T4C5H1.{i}.full" for i in ("F", "C1k", "C2k", "F.abl1")]


def test_cli_unknown_arguments_refused():
    for a in ([], ["gate"], ["gate", "7"], ["unit", "x"], ["--help"], ["unit", "1", "--force"], ["bogus", "1"]):
        with pytest.raises(SystemExit):
            RUN.main(a)


def test_run_py_not_in_code_sha_but_run_modules_are():
    names = {p.name for p in REG.code_files()}
    assert "run.py" not in names and {"run_in.py", "run_chain.py", "run_lam.py", "run_unit.py", "run_full.py"} <= names
    assert not any(n.startswith("rep") for n in names)
    assert np.isfinite(len(names))
