"""S-T-EVAL (Ж-262, Ж-263), тестировщик: общие синтетические входы для `tests/test_s18_t_eval*.py`. Никакой записи в боевые выходы; бутстрап — на малом B (`patch_boot`), константы спецификации остаются боевыми."""
import numpy as np
import pandas as pd
import pytest

from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import t_eval_cfg as C
from models_v2.s18 import t_eval_tab as T

NB = 200
TS, TLAY = "S-RCKT", "X1_T(S-RCKT)"
ALL = list(C.SHOWN) + list(T.LAYS) + ["X1_R(S-RCK)"]
GAIN = {"S-RCKT": 0.05, "S-RCKTp": 0.01, "S-RCKTs": 0.015, "S-RCKT0": 0.02, "S-RCDT": 0.01}


def calendar() -> tuple:
    """2198 дат D_M: t⁺ 2018-01-04…2026-11-10; ровно 1549 дат с d ≥ 2020-08-03 (первая — 2020-08-04); d — предыдущий рабочий день."""
    pre = pd.bdate_range(C.FIRST, "2020-08-03")
    post = pd.bdate_range("2020-08-04", C.LAST)
    pick = lambda b, k: b[np.unique(np.round(np.linspace(0, len(b) - 1, k)).astype(int))]
    tp = pick(pre, C.N_D - 1549).append(pick(post, 1549))
    return tp, tp - pd.offsets.BDay(1)


def patch_boot(mp):
    orig = S.stat_idx
    mp.setattr(S, "stat_idx", lambda n, B_=NB, mean_block=S.MEAN_BLOCK, seed=S.SEED: orig(n, NB, mean_block, seed))
    S.idx_for.cache_clear()


@pytest.fixture
def small_boot(monkeypatch):
    patch_boot(monkeypatch)
    yield
    monkeypatch.undo()
    S.idx_for.cache_clear()


def world(seed=0, gain=None):
    """rv, tp, d, F: ln F = ln rv − e·(1 − g); чем больше g, тем ряд лучше. Слой X1_T(s) берёт выигрыш ряда s."""
    rng = np.random.default_rng(seed)
    tp, d = calendar()
    n = len(tp)
    ln_rv, e0 = rng.normal(0.0, 0.5, n), rng.normal(0.0, 0.4, n)
    g = dict(GAIN, **(gain or {}))
    F = {}
    for k in ALL:
        gk = g.get(k, 0.0) if not k.startswith("X1_") else g.get(k[5:-1], 0.0) if k.startswith("X1_T") else 0.0
        F[k] = np.exp(ln_rv - (e0 + 0.15 * rng.normal(0, 1, n)) * (1.0 - gk))
    return np.exp(ln_rv), tp, d, F


def ql(rv, f):
    r = np.asarray(rv, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def losses(rv, F):
    return {k: ql(rv, v) for k, v in F.items()}


def test_calendar_has_dm_bounds_active_window_and_size():
    tp, d = calendar()
    assert len(tp) == C.N_D and str(tp.min().date()) == C.FIRST and str(tp.max().date()) == C.LAST and tp.is_monotonic_increasing and tp.is_unique
    assert int((d >= pd.Timestamp(C.ACTIVE_FROM)).sum()) == 1549 and str(tp[d >= pd.Timestamp(C.ACTIVE_FROM)][0].date()) == "2020-08-04"
    assert (tp.year == 2018).any() and (tp > pd.Timestamp("2026-02-27")).any()
