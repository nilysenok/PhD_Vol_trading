"""Синтетический мир для тестов оценки IV (не тест): 2198 дат на календаре 2018-01-04…2026-11-10, пять рядов IV настоящим `iv_run.run_one`, rck/rcd, ряды X1, W5-G, K1–K3 подменены в tmp.
Боевые данные и IV/ не читаются, не пишутся."""
import json

import numpy as np
import pandas as pd

from models_v2.s18 import iv_eval_cfg as C
from models_v2.s18 import iv_run as RUN


def calendar(n=2198):
    """649 пар t⁺ 2018-01-04…2020-08-03 и 1549 пар 2020-08-04…2026-11-10 (как в D_M: активное окно d ≥ 2020-08-03 — 1549 пар)."""
    a, b, c = pd.Timestamp("2018-01-04"), pd.Timestamp("2020-08-03"), pd.Timestamp("2026-11-10")
    pre = np.unique(np.round(np.linspace(0, (b - a).days, 649)).astype(int))
    post = np.unique(np.round(np.linspace((b - a).days + 1, (c - a).days, 1549)).astype(int))
    assert len(pre) + len(post) == n
    tp = pd.DatetimeIndex(a + pd.to_timedelta(np.concatenate([pre, post]), "D"))
    return (tp[:1] - pd.Timedelta(days=1)).append(tp[:-1]), tp


def build(tmp_path, monkeypatch, seed=11):
    n = 2198
    d, tp = calendar(n)
    r = np.random.default_rng(seed)
    rv = np.exp(r.normal(-0.5, 0.5, n))
    F0 = rv * np.exp(r.normal(0.05, 0.4, n))
    Phi = r.normal(size=(n, 4))
    pi = r.uniform(size=n)
    pd.DataFrame(dict(d=d, t_plus=tp, rv=rv, F=F0, pi=pi)).to_parquet(tmp_path / "rck.parquet")
    pd.DataFrame(dict(d=d, t_plus=tp, rv=rv, F=F0 * 1.01)).to_parquet(tmp_path / "rcd.parquet")
    (tmp_path / "IV").mkdir()
    for k, v in C.IVF.items():
        df = RUN.run_one(k[2:], d, Phi, rv / F0, F0, tp.to_numpy("datetime64[ns]"), rv)
        df.to_parquet(tmp_path / "IV" / (v + ".parquet"), index=False)
    jit = lambda s: F0 * np.exp(np.random.default_rng(s).normal(0, 0.1, n))
    x = pd.DataFrame(dict(d=d, t_plus=tp, rv=rv, K1=jit(1), K2=jit(2), K3=jit(3), F=jit(4), W5G=jit(5)))
    monkeypatch.setattr(C.K, "load", lambda: x)
    monkeypatch.setattr(C, "RCK", tmp_path / "rck.parquet")
    monkeypatch.setattr(C, "OTHER", {"S-RCK": tmp_path / "rck.parquet", "S-RCD": tmp_path / "rcd.parquet"})
    cp = tmp_path / "CHECKPOINT.json"
    cp.write_text(json.dumps({"S.IV.registered": dict(n=873, n_wide=3451, n_base=868), "S.Z.registered": dict(n=900, n_wide=3500, n_base=890)}, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    return cp, tmp_path / "IV"
