"""Общее для тестов W15 (раздел E): мутанты в памяти (копия исходника с подменой строки), синтетический мир с точными Q (пороги 5.1), поддельные пути.
Боевые CHECKPOINT/ALL_TRIALS и W15_*.csv не трогаются: всё в tmp."""
from __future__ import annotations

import functools
import json
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
S18 = ROOT / "models_v2" / "s18"
THR = {3: 0.204812411540, 4: 0.202617215622, 5: 0.200422019704}
QK3 = (THR[3] - THR[5]) / 0.02
QW = THR[3] + 0.03 * QK3
QK2 = QW / (1 - 3.388410 / 100)
W9, K1_REL = "W9-U1n", 1.05


def mutant(name: str, old: str, new: str, count: int = 1):
    """Копия модуля `name` с одной подменой `old`→`new` (ровно `count` вхождений — иначе мутант негоден)."""
    src = (S18 / (name + ".py")).read_text(encoding="utf-8")
    assert src.count(old) == count, "якорь мутанта %r: %d вхождений, ждали %d" % (old, src.count(old), count)
    m = types.ModuleType("models_v2.s18." + name + "_mut")
    m.__file__ = str(S18 / (name + ".py"))
    exec(compile(src.replace(old, new), m.__file__, "exec"), m.__dict__)
    return m


def _rescale(x: np.ndarray, q: float) -> np.ndarray:
    return x * (q / x.mean())


def losses(n: int, seed: int, qj: float, extra: tuple = ()) -> dict:
    """Дневные потери с ТОЧНЫМИ средними: W9, K2, K3 — по OSNOVA, main = qj; общий множитель z даёт корреляцию."""
    rng = np.random.default_rng(seed)
    z = rng.gamma(2.0, 0.5, n)
    f = lambda q, s: _rescale(z * (1 + s * rng.standard_normal(n) ** 2 * 0.1 + s * rng.standard_normal(n) * 0.1), q)   # noqa: E731
    out = {W9: _rescale(z, QW), "K2": f(QK2, 0.3), "K3": f(QK3, 0.3), "K1": f(QK3 * K1_REL, 0.5)}
    out["main"] = _rescale(out[W9] * (1 + 0.15 * rng.standard_normal(n)) ** 2, qj)
    for k in extra:
        out[k] = f(QW * rng.uniform(0.98, 1.06), 0.4)
    return out


def tp_index(n: int = 2198) -> pd.DatetimeIndex:
    return pd.bdate_range("2018-01-04", periods=n)


def inp_of(x: str, main: str, ctl: str, N: int, seed: int, qj: float, n: int = 2198) -> dict:
    """Вход оценщика команды x (как `load_inputs`): rv, F, L (потери с точными Q), tp, N, rows."""
    from models_v2.s18 import w15_eval as E
    names = ["S-RCK", "S-RCD", "X1", "W5-G", "W1-A", *E.REFS] + ([ctl] if ctl else [])
    names = [k for k in dict.fromkeys(names) if k not in (W9, "K1", "K2", "K3")]
    ls = losses(n, seed, qj, tuple(names))
    ls[main] = ls.pop("main")
    rng = np.random.default_rng(seed + 1)
    rv = np.full(n, 0.2)
    F = {k: np.full(n, 0.2) for k in ls}
    act = rng.random(n) < 0.35
    F[main] = np.where(act, 0.202, 0.2)
    rows = [dict(role="main", id=main)] + ([dict(role="abl", id=ctl)] if ctl else [])
    return dict(team=x, rows=rows, N=N, rv=rv, tp=tp_index(n), d=tp_index(n), F=F, L=ls, inputs={"in_" + x: "ab" * 32})


def fake_paths(tmp: Path, ckpt: dict | None = None):
    from models_v2.s18 import w1_eval_cfg as C
    ps = C.Paths(root=tmp, wave="W15")
    ps.rep.mkdir(parents=True, exist_ok=True)
    ps.ckpt.parent.mkdir(parents=True, exist_ok=True)
    ps.ckpt.write_text(json.dumps(ckpt or {}), encoding="utf-8")
    ps.trials.write_text("id,n\nx,1\n", encoding="utf-8")
    return ps


@functools.lru_cache(maxsize=None)
def world_res(qj_a3: float = 4.5):
    """Готовый результат `compute` на двух командах (DR с контролем DRr, BD с BDx) с разными N: строки/границы/годы. Кэшируется."""
    from models_v2.s18 import w15_eval as E
    qj = QW - qj_a3 / 100 * QK3
    spec = {"DR": ("W15-DR1", "W15-DRr", 1091, 11), "BD": ("W15-BD1", "W15-BDx", 1100, 12)}
    inps = {x: inp_of(x, m, c, N, s, qj) for x, (m, c, N, s) in spec.items()}
    mp = pytest_monkey()
    mp.setattr(E, "avail", lambda x, ps, cp: x in inps)
    mp.setattr(E, "load", lambda x, ps: inps[x])
    try:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            res = E.compute(fake_paths(Path(td)))
    finally:
        mp.undo()
    res["_inps"] = inps
    return res


def pytest_monkey():
    import pytest
    return pytest.MonkeyPatch()
