"""T1-T: runner.run — регистрация ДО расчёта (протокол, № 24/72/164), ключ кэша (Д5). Реестр и ряды — только в tmp."""
from __future__ import annotations

import types

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr as _reestr
from tests.gl3v_t1_helpers import caught, mutant, real


def _fr() -> pd.DataFrame:
    d = pd.bdate_range("2018-01-02", periods=40)
    rng = np.random.default_rng(0)
    rows = [pd.DataFrame({"date": d, "ticker": t, "step": 2018, "tp": d + pd.Timedelta(days=1), "y": np.exp(rng.normal(size=40)),
                          "lnf": 0.0, "f": 1.0}) for t in ("A", "B")]
    return pd.concat(rows, ignore_index=True).rename(columns={"tp": "t_plus"})


def _setup(R, tmp, code="c1", data_sha="d1"):
    """Подмена реестра и engine в модуле runner: реестр — tmp, forecast — шпион, видящий реестр в момент расчёта."""
    reg = tmp / "REESTR.csv"
    log = types.SimpleNamespace(calls=0, registered_at_calc=[])
    shim = types.SimpleNamespace(
        register=lambda *a, **k: _reestr.register(*a, path=reg, **k),
        record=lambda *a, **k: _reestr.record(*a, path=reg, **k),
        read=lambda: _reestr.read(reg), RegistryError=_reestr.RegistryError)
    eng = real("engine")

    def forecast(cfg, h, scope="dev"):
        log.calls += 1
        log.registered_at_calc.append(any(r["kind"] == "reg" and r["h"] == str(h) for r in _reestr.read(reg)))
        return _fr()

    state = types.SimpleNamespace(code=code, data=data_sha)
    R.reestr = shim
    R.engine = types.SimpleNamespace(OUT=tmp, code_sha=lambda: state.code, params_sha=eng.params_sha,
                                     data_sha=lambda: state.data, forecast=forecast, for_eval=eng.for_eval)
    return reg, log, state


def check_order_and_rows(R, tmp) -> None:
    reg, log, _ = _setup(R, tmp)
    R.run("T1-C1-X", {"k3": "c"}, 5)
    rows = _reestr.read(reg)
    assert log.registered_at_calc == [True], "расчёт начат до регистрации пары (id, h) в реестре"
    assert [r["kind"] for r in rows] == ["reg", "res"] and rows[0]["team"] == "T1" and rows[0]["h"] == "5"
    assert float(rows[1]["qlike_dev"]) > 0


def check_cache_key(R, tmp) -> None:
    """Д5: повтор с тем же ключом — без расчёта; смена cfg, кода или данных — расчёт заново."""
    reg, log, st = _setup(R, tmp)
    R.run("T1-C1-X", {"k3": "c"}, 5)
    R.run("T1-C1-X", {"k3": "c"}, 5)
    assert log.calls == 1, "тот же ключ — расчёт не повторяется"
    R.run("T1-C1-X", {"k3": "d"}, 5)
    assert log.calls == 2, "ключ кэша не зависит от параметров (подмена входа при том же ключе)"
    st.code = "c2"
    R.run("T1-C1-X", {"k3": "d"}, 5)
    assert log.calls == 3, "ключ кэша не зависит от кода"
    st.data = "d2"
    R.run("T1-C1-X", {"k3": "d"}, 5)
    assert log.calls == 4, "ключ кэша не зависит от входных данных"
    pairs = [(r["id"], r["h"]) for r in _reestr.read(reg) if r["kind"] == "reg"]
    assert pairs == [("T1-C1-X", "5")], "повтор той же пары не должен добавлять строк reg (дубли пар)"


def check_register_refuses_bad(R, tmp) -> None:
    _setup(R, tmp)
    for kw in ({"h": 7}, {"h": 5, "scope": "test"}):  # h вне (1, 5, 22); scope вне dev/full
        try:
            R.run("T1-C1-X", {}, **kw)
        except _reestr.RegistryError:
            continue
        raise AssertionError(f"реестр принял недопустимую регистрацию {kw}")


CHECKS = [check_order_and_rows, check_cache_key, check_register_refuses_bad]


@pytest.mark.parametrize("chk", CHECKS, ids=[c.__name__ for c in CHECKS])
def test_runner_honest(chk, tmp_path):
    R = real("runner")
    old = (R.reestr, R.engine)
    try:
        chk(R, tmp_path)
    finally:
        R.reestr, R.engine = old


REG_AFTER = ('    register(id, cfg, h, scope, role)\n    path, kp = engine.OUT / f"{id}_h{h}.parquet", engine.OUT / f"{id}_h{h}.key"',
             '    path, kp = engine.OUT / f"{id}_h{h}.parquet", engine.OUT / f"{id}_h{h}.key"')
MUT = [
    ("register_after_calc",
     (REG_AFTER, ("    fr.to_parquet(path)\n    kp.write_text(k)", "    register(id, cfg, h, scope, role)\n    fr.to_parquet(path)\n    kp.write_text(k)")),
     check_order_and_rows),
    ("key_without_params", (("engine.params_sha(cfg), ", ""),), check_cache_key),
    ("key_without_code", (("[engine.code_sha(), ", "["),), check_cache_key),
    ("key_without_data", (("engine.data_sha(), ", ""),), check_cache_key),
    ("all_registry_errors_swallowed", (('if "уже зарегистрирована" not in str(e):\n            raise', "pass"),), check_register_refuses_bad),
]


@pytest.mark.parametrize("tag,repl,chk", MUT, ids=[m[0] for m in MUT])
def test_runner_mutants_caught(tag, repl, chk, tmp_path):
    R = mutant("runner", *repl, tag="run_" + tag)
    assert caught(chk, R, tmp_path), f"мутант {tag} не пойман"
