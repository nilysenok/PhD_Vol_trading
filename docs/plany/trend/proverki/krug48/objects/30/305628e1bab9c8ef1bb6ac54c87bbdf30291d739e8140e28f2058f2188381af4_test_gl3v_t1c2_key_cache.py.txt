"""T1c2 (Н4-3 круга 2): ключ кэша рядов цикла 2 (Д5) — sha кода только по расчётным файлам, ключ обновляется после побайтного воспроизведения.
Реестр и ряды — только в tmp; реальные файлы кода копируются в tmp и правятся там."""
from __future__ import annotations

import shutil
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr as _reestr
from models_v2.gl3v.t1 import engine
from models_v2.gl3v.t1c2 import c2_engine, c2_runner

T1, T1C2 = Path(engine.__file__).parent, Path(c2_engine.__file__).parent
# не расчёт: правка не должна сжигать ключи рядов цикла 2
NOT_COMPUTE = [("t1", n) for n in ("report.py", "runner.py", "check.py", "full.py", "cycle.py", "run.py")] + \
              [("t1c2", n) for n in ("c2_runner.py", "c2_check.py", "c2_run.py", "c2_report.py", "c2_cycle.py")]
# расчёт: правка обязана менять sha (иначе подмена кода не даёт промаха кэша)
COMPUTE = [("t1", n) for n in ("engine.py", "feat.py", "fit.py")] + [("t1c2", n) for n in ("c2_engine.py", "c2_bns.py", "c2_feat.py", "c2_fit.py", "c2_spec.py")]


def _copy(tmp: Path, monkeypatch) -> dict:
    d = {"t1": tmp / "t1", "t1c2": tmp / "t1c2"}
    for k, src in (("t1", T1), ("t1c2", T1C2)):
        d[k].mkdir()
        for f in src.glob("*.py"):
            shutil.copy(f, d[k] / f.name)
    monkeypatch.setattr(engine, "__file__", str(d["t1"] / "engine.py"))
    monkeypatch.setattr(c2_engine, "__file__", str(d["t1c2"] / "c2_engine.py"))
    return d


def _sha_after_edit(tmp_path, monkeypatch, pkg: str, name: str) -> tuple:
    d = _copy(tmp_path, monkeypatch)
    before = c2_engine.code_sha()
    with open(d[pkg] / name, "a", encoding="utf-8") as f:
        f.write("\n# правка\n")
    return before, c2_engine.code_sha()


@pytest.mark.parametrize("pkg,name", NOT_COMPUTE)
def test_code_sha_ignores_non_compute_files(tmp_path, monkeypatch, pkg, name):
    before, after = _sha_after_edit(tmp_path, monkeypatch, pkg, name)
    assert before == after, f"правка {pkg}/{name} меняет sha расчётного кода T1c2 — кэш сгорает"


@pytest.mark.parametrize("pkg,name", COMPUTE)
def test_code_sha_tracks_compute_files(tmp_path, monkeypatch, pkg, name):
    before, after = _sha_after_edit(tmp_path, monkeypatch, pkg, name)
    assert before != after, f"правка {pkg}/{name} не меняет sha: подмена расчёта не даёт промаха кэша"


def _frame(scale: float = 1.0) -> pd.DataFrame:
    d = pd.bdate_range("2018-01-02", periods=30)
    rng = np.random.default_rng(1)
    rows = [pd.DataFrame({"date": d, "ticker": t, "step": 2018, "t_plus": d + pd.Timedelta(days=1), "y": np.exp(rng.normal(size=30)),
                          "lnf": 0.0, "F": 1.0, "f": scale, "s2": 0.0, "n_pool": 0}) for t in ("A", "B")]
    return pd.concat(rows, ignore_index=True)


def _setup(monkeypatch, tmp: Path, frames: list) -> types.SimpleNamespace:
    reg = tmp / "REESTR.csv"
    shim = types.SimpleNamespace(register=lambda *a, **k: _reestr.register(*a, path=reg, **k), record=lambda *a, **k: _reestr.record(*a, path=reg, **k),
                                 RegistryError=_reestr.RegistryError)
    st = types.SimpleNamespace(calls=0)

    def forecast(cfg, h, scope="dev"):
        st.calls += 1
        return frames[min(st.calls, len(frames)) - 1].copy()

    monkeypatch.setattr(c2_runner, "reestr", shim)
    monkeypatch.setattr(c2_runner, "_data_sha", lambda: "d1")
    monkeypatch.setattr(c2_runner.engine, "OUT", tmp)
    monkeypatch.setattr(c2_runner.c2_engine, "forecast", forecast)
    return st


CFG = {"timing": "d0", "het": "fe"}


def test_key_refreshed_after_bytewise_reproduction(tmp_path, monkeypatch):
    fr = _frame()
    st = _setup(monkeypatch, tmp_path, [fr])
    fr.to_parquet(tmp_path / "X_h1.parquet")
    (tmp_path / "X_h1.key").write_text("ключ-устаревшего-кода")
    raw = (tmp_path / "X_h1.parquet").read_bytes()
    c2_runner.run("X", CFG, 1, "dev")
    assert st.calls == 1
    assert (tmp_path / "X_h1.parquet").read_bytes() == raw, "закрытый ряд не должен перезаписываться"
    assert (tmp_path / "X_h1.key").read_text() == c2_runner.key_of(CFG, 1, "dev"), "ключ не обновлён после побайтного воспроизведения"
    c2_runner.run("X", CFG, 1, "dev")
    assert st.calls == 1, "второй запуск должен идти из кэша"


def test_stale_key_with_different_series_is_refused_and_key_kept(tmp_path, monkeypatch):
    _setup(monkeypatch, tmp_path, [_frame(scale=1.5)])
    _frame().to_parquet(tmp_path / "X_h1.parquet")
    (tmp_path / "X_h1.key").write_text("старый")
    raw = (tmp_path / "X_h1.parquet").read_bytes()
    with pytest.raises(RuntimeError, match="не воспроизводится"):
        c2_runner.run("X", CFG, 1, "dev")
    assert (tmp_path / "X_h1.parquet").read_bytes() == raw
    assert (tmp_path / "X_h1.key").read_text() == "старый"
