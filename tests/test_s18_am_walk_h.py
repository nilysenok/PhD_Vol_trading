"""AM-SYN, тестировщик: общие вещи тестов прохода (S_AM_SPEC разд. 2, 4, 5, 8, 10). Реальная RV t⁺ не читается:
F⁰ берётся из ctx с единичной rv-заглушкой, Y = F⁰·Z синтетическая; ctx/walk — только боевой путь `am_walk`."""
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

from models_v2.s18 import am_walk as AW
from models_v2.s18 import iv_syn as IS
from models_v2.s18 import r_walk as RW

N, KINDS = 2198, ("AM", "AMT", "AMX", "AMP")
SEED = (20261113, 268)
ONE = np.timedelta64(1, "D")


def noise(r: int) -> np.ndarray:
    return IS.noise(np.random.default_rng(np.random.SeedSequence([*SEED, r])), N, "cal")


@lru_cache(maxsize=1)
def stub():
    return AW.ctx("AMT", np.ones(N))


def f0() -> np.ndarray:
    return np.exp(stub().lnf0)


def y_null(r: int = 0) -> np.ndarray:
    return f0() * noise(r)


def dates() -> pd.DatetimeIndex:
    return pd.DatetimeIndex(stub().x["d"])


def tplus() -> np.ndarray:
    return np.asarray(stub().x["t_plus"], "datetime64[ns]")


@lru_cache(maxsize=1)
def months() -> list:
    return RW.month_bounds(stub())


def active_months() -> list:
    return [(a, b) for a, b in months() if dates()[a] >= pd.Timestamp("2020-08-03")]


def one_day_months() -> list:
    """Активные месяцы, где есть пара с t⁺ = D + 1 календарный день (иначе «закрыто + 1» ничего не добавляет)."""
    tp, d = tplus(), dates()
    return [(a, b) for a, b in active_months() if (tp == np.datetime64(d[a]) + ONE).any()]


def run(kind: str, y, positions=None) -> pd.DataFrame:
    return AW.walk(kind, AW.ctx(kind, y), positions=positions).reset_index(drop=True)


def corrupt(y, a: int) -> np.ndarray:
    """Копия Y, где испорчены пары с t⁺ > D = d[a] (в том числе t⁺ = D + 1)."""
    y2 = np.array(y, float)
    m = tplus() > np.datetime64(dates()[a])
    y2[m] = y2[m] * 37.0 + 5.0
    return y2


def same(a: pd.DataFrame, b: pd.DataFrame, cols=None) -> bool:
    cols = list(a.columns) if cols is None else cols
    try:
        pd.testing.assert_frame_equal(a[cols].reset_index(drop=True), b[cols].reset_index(drop=True), check_exact=True)
        return True
    except AssertionError:
        return False


def coef_cols(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c in ("lam", "c", "m", "n_train", "active") or c.startswith(("w_", "G_", "gam_", "th_", "theta_"))]


def pit_ok(kind: str, a: int, y=None) -> bool:
    """True, если порча Y пар с t⁺ > D не меняет строку дня D (все колонки) и коэффициенты месяца D."""
    y = y_null(0) if y is None else y
    base, bad = run(kind, y, [a]), run(kind, corrupt(y, a), [a])
    cc = coef_cols(base)
    out = [c for c in base.columns if c != "rv"]      # rv дня D — сама испорченная цель (вход, не выход)
    return same(base.iloc[a:a + 1], bad.iloc[a:a + 1], out) and same(base.iloc[a:a + 1], bad.iloc[a:a + 1], cc)


def patch_everywhere(monkeypatch, orig, new):
    n = 0
    for name, mod in list(sys.modules.items()):
        if mod is None or not name.startswith("models_v2"):
            continue
        for k, v in list(vars(mod).items()):
            if v is orig:
                monkeypatch.setattr(mod, k, new)
                n += 1
    assert n > 0, "ссылок на подменяемую функцию не найдено"
