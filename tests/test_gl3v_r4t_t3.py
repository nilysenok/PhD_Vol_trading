"""Р3-TST4: LightGBM циклов 4 и 5 (`t3c4.run/fit`, `t3c5.run/fit`) — регистрация до счёта, `--check-reg`, `record`, отказ перезаписи, разбор команд.
Реестр и ряды — в tmp; обучения нет (матрицы подменены бомбой); мутанты — копии `run.py` в scratchpad."""
from __future__ import annotations

import os
import types

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr as real_reestr
from models_v2.gl3v.t3 import c2core
from models_v2.gl3v.t3c4 import fit as fit4, run as run4
from models_v2.gl3v.t3c5 import fit as fit5, run as run5
from tests.test_gl3v_r4t_util import mutant

CYCLES = {"c4": (fit4, run4, "T3c4", "models_v2/gl3v/t3c4/run.py"), "c5": (fit5, run5, "T3c5", "models_v2/gl3v/t3c5/run.py")}


def series(seed: float = 0.0) -> pd.DataFrame:
    d = pd.bdate_range("2018-01-02", periods=60)
    rng = np.random.default_rng(2)
    return pd.concat([pd.DataFrame({"date": d, "ticker": t, "rv": np.exp(rng.normal(size=60)), "f": np.exp(rng.normal(size=60) * 0.1 + seed)})
                      for t in ("A", "B")], ignore_index=True)


class Env:
    def __init__(self, tmp_path, fit, run, monkeypatch):
        self.fit, self.run, self.out, self.reg = fit, run, tmp_path, tmp_path / "REESTR.csv"
        p = self.reg
        self.shim = types.SimpleNamespace(register=lambda *a, **k: real_reestr.register(*a, path=p, **k), record=lambda *a, **k: real_reestr.record(*a, path=p, **k),
                                          read=lambda: real_reestr.read(p), RegistryError=real_reestr.RegistryError)
        for m in (fit, run):
            monkeypatch.setattr(m, "reestr", self.shim)
        monkeypatch.setattr(fit, "OUT", tmp_path)
        monkeypatch.setattr(fit, "key_of", lambda step, scope: f"key-{step}-{scope}")
        monkeypatch.setattr(c2core, "matrix2", lambda *a, **k: (_ for _ in ()).throw(AssertionError("матрица прочитана до проверки регистрации")))
        self.rows = lambda: real_reestr.read(p)


@pytest.fixture(params=sorted(CYCLES))
def env(request, tmp_path, monkeypatch):
    fit, run, pfx, rel = CYCLES[request.param]
    e = Env(tmp_path, fit, run, monkeypatch)
    e.pfx, e.rel, e.mp = pfx, rel, monkeypatch
    return e


def first_step(fit):
    return next(iter(fit.STEP))


def test_registration_before_calc_refuses_unregistered_and_reads_no_matrix(env):
    st = first_step(env.fit)
    with pytest.raises(SystemExit, match="не зарегистрирован"):
        env.fit.run_series(st, 42, "dev")
    assert not list(env.out.glob("*.parquet")) and not list(env.out.glob("*.json"))


def test_registered_row_must_match_key_and_code(env):
    st = first_step(env.fit)
    cfg, h = env.fit.STEP[st][0], env.fit.STEP[st][2]
    chk = env.fit._registered if env.pfx == "T3c4" else env.fit.registered
    env.shim.register(cfg, "T3", "x", "dev", env.fit.CODE, "key-ok", "", h=h)
    chk(cfg, h, "key-ok")  # честная строка принимается
    with pytest.raises(SystemExit):
        chk(cfg, h, "key-other")
    env.shim.register(cfg + "2", "T3", "x", "dev", "OTHER-CODE", "k", "", h=h)
    with pytest.raises(SystemExit):
        chk(cfg + "2", h, "k")
    with pytest.raises(SystemExit):
        chk(cfg, 5 if h != 5 else 1, "key-ok")  # строка есть, но на другом h


def test_existing_series_is_never_overwritten(env):
    st = first_step(env.fit)
    cfg, h = env.fit.STEP[st][0], env.fit.STEP[st][2]
    (env.out / f"{cfg}.h{h}.s42.parquet").write_bytes(b"x")
    with pytest.raises(FileExistsError):
        env.fit.run_series(st, 42, "dev")
    assert (env.out / f"{cfg}.h{h}.s42.parquet").read_bytes() == b"x"
    (env.out / f"{cfg}.h{h}.s43.json").write_text("{}")  # лишь json от прежней записи — тоже отказ
    with pytest.raises(FileExistsError):
        env.fit.run_series(st, 43, "dev")


def test_geo_avg_needs_registration_and_refuses_overwrite(env):
    steps = [s for s, v in env.fit.STEP.items() if v[1]]
    st = steps[0]
    a, b, h = env.fit.STEP[st][:3]
    with pytest.raises(SystemExit, match="не зарегистрирован"):
        env.fit.geo_avg(st, "dev")
    env.shim.register(b, "T3", "x", "dev", env.fit.CODE, f"key-{st}-devav", "", h=h)
    (env.out / f"{b}.h{h}.s0.parquet").write_bytes(b"old")
    with pytest.raises(FileExistsError):
        env.fit.geo_avg(st, "dev")


def test_check_reg_flags_series_older_than_registration_or_without_it(env, capsys):
    st = first_step(env.fit)
    cfg, h = env.fit.STEP[st][0], env.fit.STEP[st][2]
    p = env.out / f"{cfg}.h{h}.s42.parquet"
    series().to_parquet(p)
    assert env.run.check_reg() == 1, "ряд без регистрации"
    env.shim.register(cfg, "T3", "x", "dev", env.fit.CODE, "k", "", h=h)
    os.utime(p, (1.0e9, 1.0e9))  # ряд старше регистрации
    assert env.run.check_reg() == 1 and cfg in capsys.readouterr().out
    os.utime(p, None)
    os.utime(p, (4.0e9, 4.0e9))
    assert env.run.check_reg() == 0


def test_check_reg_mutant_without_mtime_is_caught(env):
    m = mutant(env.rel, "no_mtime", ("p.stat().st_mtime < datetime.fromisoformat(r[\"time\"]).timestamp()", "False"))
    env.mp.setattr(m, "fit", env.fit)
    env.mp.setattr(m, "reestr", env.shim)
    st = first_step(env.fit)
    cfg, h = env.fit.STEP[st][0], env.fit.STEP[st][2]
    p = env.out / f"{cfg}.h{h}.s42.parquet"
    series().to_parquet(p)
    env.shim.register(cfg, "T3", "x", "dev", env.fit.CODE, "k", "", h=h)
    os.utime(p, (1.0e9, 1.0e9))
    assert env.run.check_reg() == 1 and m.check_reg() == 0, "мутант пропускает ряд, записанный раньше регистрации; честный код — нет"


def test_record_writes_result_only_after_series_file_and_once(env):
    st = [s for s, v in env.fit.STEP.items() if v[1] or env.pfx == "T3c5"][0]
    v = env.fit.STEP[st]
    cfg, h = v[0], v[2]
    i = v[1] or cfg
    sd = 0 if v[1] else 42
    env.shim.register(i, "T3", "x", "dev", env.fit.CODE, "k", "", h=h)
    env.run.record("dev")
    assert not [r for r in env.rows() if r["kind"] == "res"], "ряда на диске нет — результат записан раньше ряда"
    series().to_parquet(env.out / f"{i}.h{h}.s{sd}.parquet")
    env.run.record("dev")
    env.run.record("dev")
    res = [r for r in env.rows() if r["kind"] == "res" and r["id"] == i]
    assert len(res) == 1 and float(res[0]["qlike_dev"]) > 0


def test_main_refuses_with_2_and_calls_nothing(env):
    fit, run = env.fit, env.run
    calls = []
    for name in ("register", "run_series", "geo_avg", "run_shr", "timed"):
        if hasattr(fit, name):
            env.mp.setattr(fit, name, lambda *a, _n=name, **k: calls.append(_n))
    bad = [[], ["--bogus"], ["register"], ["register", "mid"], ["compute", "NOPE", "42", "dev"], ["compute", first_step(fit), "7", "dev"],
           ["compute", first_step(fit), "x", "dev"], ["compute", first_step(fit), "42", "all"], ["avg", "NOPE", "dev"], ["record"], ["record", "all"], ["--check-reg", "x"]]
    for a in bad:
        assert run.main(list(a)) == 2, a
    assert calls == []


def _unknown_step_rows(env, fit):
    try:
        fit.register("dev", ("NOPE_STEP",))
    except (ValueError, SystemExit, KeyError):
        pass
    return [r["id"] for r in env.rows()]


def _full_rows(env, fit):
    try:
        fit.register("full", tuple(fit.STEP))
    except SystemExit:
        pass
    return [r["id"] for r in env.rows() if r["scope"] == "full"]


def _fit_mutant(env, tag, *repl):
    m = mutant(env.rel.replace("run.py", "fit.py"), tag, *repl)
    env.mp.setattr(m, "reestr", env.shim)
    env.mp.setattr(m, "OUT", env.out)
    env.mp.setattr(m, "key_of", lambda step, scope: f"key-{step}-{scope}")
    return m


def test_unknown_step_name_refuses_before_registering_anything(env):
    assert _unknown_step_rows(env, env.fit) == []


def test_unknown_step_mutant_without_check_is_caught(env):
    m = _fit_mutant(env, "no_check_steps", ("    _check_steps(scope, steps)\n    have", "    have"))
    assert _unknown_step_rows(env, m), "мутант без отказа записывает карточку при неизвестной ступени; честный код — нет"


def test_full_registration_without_acceptance_refuses_and_main_without_steps_too(env):
    assert _full_rows(env, env.fit) == []
    try:
        env.run.main(["register", "full"])
    except SystemExit:
        pass
    assert not [r for r in env.rows() if r["scope"] == "full"]


def test_full_registration_mutant_without_acceptance_check_is_caught(env):
    m = _fit_mutant(env, "no_accept_check", ('    if scope != "full":\n        return\n', "    return\n"))
    assert _full_rows(env, m), "мутант без проверки принятия регистрирует full для всех ступеней; честный код — нет"


def test_register_dev_is_idempotent_and_registers_card_once(env):
    env.fit.register("dev", tuple(env.fit.STEP))
    n = len(env.rows())
    env.fit.register("dev", tuple(env.fit.STEP))
    rows = env.rows()
    assert len(rows) == n and sum(r["id"].endswith(".CARD") for r in rows) == 1
    assert all(r["kind"] == "reg" and r["code_sha"] == env.fit.CODE for r in rows)
