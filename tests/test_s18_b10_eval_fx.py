"""S-B10-EVAL-1 (Ж-260), тестировщик: общие синтетические входы для `tests/test_s18_b10_eval*.py`.
Боевой путь — `b10_eval.compute` (таблицы, статистика, наборы, A-B10, B10-DEC); подменяются только чтение сохранённых прогнозов и параметры/выбор по месяцам (заглушки).
Никакой записи в боевые выходы; бутстрап — малый B (`patch_boot`). Календарь: 2198 дат D_M, активное окно d ≥ 2020-08-03 = 1549 дат."""
import numpy as np
import pandas as pd
import pytest

from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import b10_eval as E
from models_v2.s18 import b10_eval_cfg as C
from models_v2.s18 import b10_eval_par as PAR

NB = 200
B, BP, BC, BS, BF, RK, RD, W = "S-B10", "S-B10P", "S-B10C", "S-B10S", "S-B10F", "S-RCK", "S-RCD", "W5-G"
BASE_SERIES = ["K1", "K2", "K3", "B_mix", "X1", W]
ALL = BASE_SERIES + list(C.SERIES) + list(C.LAYERS)
COMP_OK = "π и C обучаются, изменение F устойчиво"


def calendar() -> pd.DatetimeIndex:
    a = pd.bdate_range("2018-01-04", "2020-07-31")
    b = pd.bdate_range("2020-08-04", C.LAST)
    ia, ib = np.unique(np.round(np.linspace(0, len(a) - 1, 649)).astype(int)), np.unique(np.round(np.linspace(0, len(b) - 1, 1549)).astype(int))
    ib[-1] = len(b) - 1
    return a[ia].append(b[ib])


def patch_boot(mp):
    orig = S.stat_idx
    mp.setattr(S, "stat_idx", lambda n, B_=NB, mean_block=S.MEAN_BLOCK, seed=S.SEED: orig(n, NB, mean_block, seed))
    S.idx_for.cache_clear()


def world(gain=None, seed=0, noise=0.03):
    """lnF = ln rv − e·(1 − g): чем больше g (скаляр или массив по датам), тем лучше ряд; слой берёт g своего ряда."""
    rng = np.random.default_rng(seed)
    tp = calendar()
    n = len(tp)
    assert n == C.N_D
    ln_rv, e0 = rng.normal(0.0, 0.5, n), rng.normal(0.0, 0.4, n)
    g = dict(gain or {})
    F = {k: np.exp(ln_rv - (e0 + noise * rng.normal(0, 1, n)) * (1.0 - g.get(C.LAYERS.get(k, k), 0.0))) for k in ALL}
    rv = np.exp(ln_rv)
    d = tp - pd.offsets.BDay(1)
    base = pd.DataFrame({"d": d, "t_plus": tp, "rv": rv})
    frames = {k: base.copy() for k in C.B10S + (RD, RK)}
    return rv, tp, d, F, frames


def inputs(gain=None, noise=0.03, N=863, N_wide=3431):
    rv, tp, d, F, frames = world(gain, noise=noise)
    return dict(rv=rv, tp=tp, d=d, F=F, frames=frames, N=N, N_wide=N_wide)


def patch_eval(mp, inp):
    """sha d / t⁺ / RV синтетических рядов вместо боевых; params / sel — заглушки (проверяющий их не читает)."""
    mp.setattr(C, "WANT", {c: C.sha16(inp["frames"][RK][c]) for c in ("d", "t_plus", "rv")})
    dummy = pd.DataFrame({"a": [1.0]})
    mp.setattr(PAR, "params", lambda frames: dummy)
    mp.setattr(PAR, "sel", lambda frames: dummy)


def synth_t(inp, comp=None):
    return E.compute(inp, comp)


def copy_t(t):
    return {k: (v.copy() if isinstance(v, pd.DataFrame) else v) for k, v in t.items()}


def test_calendar_has_dm_bounds_active_window_and_size():
    t = calendar()
    d = t - pd.offsets.BDay(1)
    assert len(t) == C.N_D and str(t.min().date()) == C.FIRST and str(t.max().date()) == C.LAST and t.is_monotonic_increasing and t.is_unique
    m = np.asarray(d >= pd.Timestamp(C.ACTIVE_FROM))
    assert int(m.sum()) == 1549 and str(t[m].min().date()) == "2020-08-04" and (t.year == 2022).any() and (t.year == 2018).any()


@pytest.fixture
def small_boot(monkeypatch):
    patch_boot(monkeypatch)
    yield
    monkeypatch.undo()
    S.idx_for.cache_clear()
