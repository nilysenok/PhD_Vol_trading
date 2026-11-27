"""Р1-D (б): `t1.runner.run` не перезаписывает закрытый ряд под тем же id; `report.py` не входит в хэш расчётного кода T1.

Реестр и ряды — в tmp; боевые `data/regen/gl3v/T1` и `REESTR.csv` не читаются и не пишутся."""
from __future__ import annotations

import ast
import importlib.util
import shutil
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr as _reestr
from models_v2.gl3v.t1 import engine as real_engine
from models_v2.gl3v.t1 import runner

T1DIR = Path(real_engine.__file__).parent


def _fr(shift: float = 0.0) -> pd.DataFrame:
    d = pd.bdate_range("2018-01-02", periods=40)
    rng = np.random.default_rng(0)
    rows = [pd.DataFrame({"date": d, "ticker": t, "step": 2018, "tp": d + pd.Timedelta(days=1), "y": np.exp(rng.normal(size=40)) + shift,
                          "lnf": 0.0, "f": 1.0}) for t in ("A", "B")]
    return pd.concat(rows, ignore_index=True).rename(columns={"tp": "t_plus"})


@pytest.fixture
def env(tmp_path, monkeypatch):
    reg = tmp_path / "REESTR.csv"
    shim = types.SimpleNamespace(register=lambda *a, **k: _reestr.register(*a, path=reg, **k),
                                 record=lambda *a, **k: _reestr.record(*a, path=reg, **k),
                                 read=lambda: _reestr.read(reg), RegistryError=_reestr.RegistryError)
    state = types.SimpleNamespace(code="c1", frame=_fr(), calls=0)

    def forecast(cfg, h, scope="dev"):
        state.calls += 1
        return state.frame.copy()

    monkeypatch.setattr(runner, "reestr", shim)
    monkeypatch.setattr(runner, "engine", types.SimpleNamespace(
        OUT=tmp_path, code_sha=lambda: state.code, params_sha=real_engine.params_sha, data_sha=lambda: "d1", forecast=forecast,
        for_eval=real_engine.for_eval))
    state.dir = tmp_path
    return state


def test_closed_series_with_other_numbers_is_not_overwritten(env):
    runner.run("T1-C1-X", {"k3": "c"}, 5)
    p = env.dir / "T1-C1-X_h5.parquet"
    before = p.read_bytes()
    env.code, env.frame = "c2", _fr(shift=0.5)  # код изменён после записи, новый расчёт даёт другие числа
    with pytest.raises(RuntimeError, match="не перезаписываются"):
        runner.run("T1-C1-X", {"k3": "c"}, 5)
    assert p.read_bytes() == before, "закрытый ряд перезаписан под тем же id"


def test_closed_series_reproduced_bytewise_is_kept(env):
    first = runner.run("T1-C1-X", {"k3": "c"}, 5)
    p = env.dir / "T1-C1-X_h5.parquet"
    before = p.read_bytes()
    env.code = "c2"  # ключ устарел (код другой), числа те же: ряд принимается без перезаписи
    again = runner.run("T1-C1-X", {"k3": "c"}, 5)
    assert p.read_bytes() == before
    pd.testing.assert_frame_equal(first, again)
    assert (env.dir / "T1-C1-X_h5.key").read_text() == runner.key_of({"k3": "c"}, 5, "dev"), "ключ воспроизведённого ряда не обновлён"


def test_report_not_imported_by_calculation_modules():
    """отчёт читает расчёт, а не наоборот: правка report.py не может менять ряд."""
    for f in sorted(T1DIR.glob("*.py")):
        if f.name in ("report.py", "full.py"):  # full.py — отчётный прогон: сам вызывает расчёт и отчёт
            continue
        for n in ast.walk(ast.parse(f.read_text())):
            names = [a.name for a in n.names] if isinstance(n, (ast.Import, ast.ImportFrom)) else []
            mod = getattr(n, "module", "") or ""
            assert not (mod.endswith("t1.report") or "report" in names or any(x.endswith("t1.report") for x in names)), f"{f.name} импортирует report"


def _engine_copy(tmp_path, name: str):
    d = tmp_path / name
    shutil.copytree(T1DIR, d, ignore=shutil.ignore_patterns("__pycache__"))
    return d


def _load(d):
    spec = importlib.util.spec_from_file_location(f"_t1eng_{d.name}", d / "engine.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_code_sha_ignores_report_py(tmp_path):
    a, b = _engine_copy(tmp_path, "a"), _engine_copy(tmp_path, "b")
    (b / "report.py").write_text((b / "report.py").read_text() + "\n# правка отчёта\n")
    assert _load(a).code_sha() == _load(b).code_sha(), "правка report.py меняет ключ кэша рядов"


def test_code_sha_tracks_calculation_code(tmp_path):
    """контроль мутации «из хэша выброшено лишнее»: правка расчётного модуля обязана менять sha."""
    a, b = _engine_copy(tmp_path, "a"), _engine_copy(tmp_path, "b")
    (b / "fit.py").write_text((b / "fit.py").read_text() + "\n# правка расчёта\n")
    assert _load(a).code_sha() != _load(b).code_sha()
