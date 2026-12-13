"""Общие подмены для тестов RR-RUN-T (UT.G1; № 174, 185): проход, реестр, CHECKPOINT и каталог выходов — в `tmp_path`.
Боевые `RR/`, `ALL_TRIALS.csv`, CHECKPOINT не читаются и не пишутся (`RG.TRIALS/CKPT` перенаправлены). Реальные ряды и потери S-RR не считаются.
При `RR_MUT_DIR` — `rr_run.py` из него (мутанты: `test_s18_rr_run_mut.py`); `HERE` остаётся боевым каталогом (sha замыкания)."""
import hashlib
import importlib.util
import os
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_walk as W
from models_v2.s18 import rr_reg as RG
from models_v2.s18 import rr_walk as RW

S18 = Path(__file__).resolve().parents[1] / "models_v2/s18"
N = 8


def _module():
    d = os.environ.get("RR_MUT_DIR")
    if not d or not (Path(d) / "rr_run.py").exists():
        from models_v2.s18 import rr_run
        return rr_run
    spec = importlib.util.spec_from_file_location("rr_run_under_test", Path(d) / "rr_run.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.HERE = S18
    return m


RUN = _module()


def _frame(kind, seed, rck):
    rng, form = np.random.default_rng(seed), RW.KINDS[kind][0]
    df, month = rck.copy(), np.arange(N) // 2
    for j, n in enumerate(CM.NAMES[form]):
        df[n] = (rng.normal(size=4) + j)[month]
    for q in ("lam", "c", "m"):
        df[q] = rng.normal(size=4)[month]
    df["C"] = rng.normal(size=N)
    return df


@pytest.fixture
def env(tmp_path, monkeypatch):
    d = pd.bdate_range("2020-08-03", periods=N)
    rck = pd.DataFrame({"d": d, "t_plus": d + pd.offsets.BDay(1), "rv": np.random.default_rng(1).uniform(1, 2, N)})
    r_dir, out = tmp_path / "R", tmp_path / "RR"
    r_dir.mkdir(), out.mkdir()
    rck.to_parquet(r_dir / "rck.parquet", index=False)
    trials, ckpt = tmp_path / "ALL_TRIALS.csv", tmp_path / "CHECKPOINT.json"
    pd.DataFrame({"id": list(RG.IDS)}).to_csv(trials, index=False)
    ckpt.write_text("{}")
    e = types.SimpleNamespace(out=out, rck=rck, trials=trials, ckpt=ckpt, calls=[], sha=[0], bump=0, bad=[], hook=None,
                              frames={k: _frame(k, i, rck) for i, k in enumerate(RUN.KINDS)})

    def walk(kind, positions=None, work=None):
        e.calls.append(kind)
        e.sha[0] += e.bump
        if e.hook:
            e.hook(kind, positions)
        if positions is None:
            return "parts"
        f, cols = e.frames[kind], list(CM.NAMES[RW.KINDS[kind][0]])
        return [(a, a + 2, {"C": f["C"].to_numpy()[a:a + 2], "theta": f[cols].to_numpy()[a], **{q: f[q].to_numpy()[a] for q in ("lam", "c", "m")}}) for a in sorted(positions)]

    monkeypatch.setattr(W, "R_DIR", r_dir)
    monkeypatch.setattr(RG, "TRIALS", trials)
    monkeypatch.setattr(RG, "CKPT", ckpt)
    monkeypatch.setattr(RW, "walk", walk)
    monkeypatch.setattr(RW, "assemble", lambda kind, parts: e.frames[kind].copy())
    monkeypatch.setattr(RW, "base", lambda: {"x": {"d": pd.Series(d)}})
    monkeypatch.setattr(RW, "ctx_of", lambda kind: None)
    monkeypatch.setattr(W, "month_bounds", lambda ctx: [(0, 2), (2, 4), (4, 6), (6, 8)])
    monkeypatch.setattr(RUN, "modules_sha", lambda: {"m.py": str(e.sha[0])})
    monkeypatch.setattr(RG, "require", lambda cfg, trials=trials, _o=RG.require: _o(cfg, trials))
    monkeypatch.setattr(RG, "check", lambda *a, **k: list(e.bad))
    return e


def files(out):
    return sorted(p.name for p in out.glob("*.parquet")) + sorted(p.name for p in out.glob("*.tmp"))


def sha(out):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir()) if p.is_file()}
