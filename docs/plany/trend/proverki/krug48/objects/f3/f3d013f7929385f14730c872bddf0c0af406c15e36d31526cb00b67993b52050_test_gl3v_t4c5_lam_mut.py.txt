"""Р5-C5H1, G8: мутации `lam.py` — «квантиль обрезки по всей выборке» и «m̄ медианой» (карточка C5_CARD_h1.md, мутант № 10).

Мутант — копия исходника в отдельном модуле (в `sys.modules` не попадает, `lam.py` не меняется, подмен глобалов нет — класс № 43).
Ловит независимая эталонная реализация Λ2c (префиксы глобального порядка пар по t⁺, без `bisect`) и PIT-проверка «будущее не меняет прошлое».
"""
import bisect  # noqa: F401  (мутант исполняется в собственном пространстве имён)
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c5 import lam

SRC = Path(lam.__file__).read_text()
Q_LINE = "q = hist[min(int(QUANT * len(hist)), len(hist) - 1)] if len(hist) >= 2 else dev"
M_LINE = 'm = pool["sum"] / pool["n"] if pool["n"] else 0.0'
LOOP = "    out, ptr = np.ones(len(df)), 0"


def build(old: str, new: str, extra_before_loop: str = "") -> types.ModuleType:
    assert SRC.count(old) == 1, f"строка мутации не найдена: {old}"
    src = SRC.replace(old, new)
    if extra_before_loop:
        assert SRC.count(LOOP) == 1
        src = src.replace(LOOP, extra_before_loop + "\n" + LOOP)
    mod = types.ModuleType("lam_mutant_copy")
    exec(compile(src, "lam_mutant_copy", "exec"), mod.__dict__)
    return mod


def mut_quantile_whole():
    return build(Q_LINE, "q = WHOLE[min(int(QUANT * len(WHOLE)), len(WHOLE) - 1)]", "    WHOLE = np.sort((e - np.mean(e)) ** 2)")


def mut_median_mbar():
    return build(M_LINE, "m = float(np.median(e[order[: ptr - 1]])) if ptr > 1 else 0.0")


def panel(n_days=420, names=3, seed=7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2019-01-01", periods=n_days + 1)
    rows = []
    for i in range(names):
        e = rng.lognormal(0.0, 0.9, n_days) - 1.0 + 0.4 * (i + 1) * (rng.random(n_days) < 0.05)  # скошено: среднее ≠ медиана, хвосты
        for k in range(n_days):
            rows.append((days[k], f"T{i}", days[k + 1], float(np.exp(-7.0 + e[k])), -7.0))
    return pd.DataFrame(rows, columns=["date", "ticker", "tp", "y", "lf"]).sort_values(["date", "ticker"]).reset_index(drop=True)


def reference(df: pd.DataFrame, own: bool = True) -> np.ndarray:
    """Эталон Λ2c: пары в порядке (t⁺, строка); закрытые на d — префикс этого порядка."""
    e = np.log(df["y"].to_numpy() / np.exp(df["lf"].to_numpy()))
    tick, tp, d = df["ticker"].to_numpy(), df["tp"].to_numpy("datetime64[ns]"), df["date"].to_numpy("datetime64[ns]")
    names = sorted(set(tick))
    owner = {t: names[i if own else (i + 1) % len(names)] for i, t in enumerate(names)}
    order = np.lexsort((np.arange(len(df)), tp))
    eo, to = e[order], tick[order]
    a = 1.0 - 0.5 ** (1.0 / lam.HALF)
    c = np.zeros(len(eo))
    devs = []
    for j in range(len(eo)):
        m = eo[:j].mean() if j else 0.0
        dev = (eo[j] - m) ** 2
        q = np.sort(devs)[min(int(lam.QUANT * j), j - 1)] if j >= 2 else dev
        c[j] = min(dev, q)
        devs.append(dev)
    csum = np.cumsum(c)
    s2 = {t: [] for t in names}      # t -> [(позиция в порядке, s2 после пары, число пар)]
    for j in range(len(eo)):
        h = s2[to[j]]
        h.append((j, c[j] if not h else (1 - a) * h[-1][1] + a * c[j], len(h) + 1))
    tps = tp[order]
    out = np.ones(len(df))
    for k in range(len(df)):
        cnt = int(np.searchsorted(tps, d[k], side="right"))
        if cnt < lam.MIN_SES * len(names):
            continue
        h = [r for r in s2[owner[tick[k]]] if r[0] < cnt]
        if h:
            _, s, n = h[-1]
            out[k] = np.exp(np.clip(0.5 * (s - csum[cnt - 1] / cnt) * n / (n + lam.K_SHRINK), -lam.CAP, lam.CAP))
    return out


@pytest.fixture(scope="module")
def df():
    return panel()


@pytest.fixture(scope="module")
def ref(df):
    return reference(df)


def test_honest_lam_equals_reference_and_not_vacuous(df, ref):
    got = lam._mult(df, True)
    assert np.allclose(got, ref, rtol=0, atol=1e-12)
    assert (np.abs(ref - 1.0) > 1e-3).sum() > 300
    assert np.allclose(lam._mult(df, False), reference(df, own=False), rtol=0, atol=1e-12)


def future_broken(df, cut):
    m = df["tp"] > cut
    return df.assign(y=np.where(m, df["y"] * 4.0, df["y"]))


def past_changes(mod, df, cut):
    a, b = mod._mult(df, True), mod._mult(future_broken(df, cut), True)
    k = (df["date"] <= cut).to_numpy()
    return float(np.abs(a[k] - b[k]).max())


CUT = pd.Timestamp("2020-06-10")


def test_honest_is_pit_by_same_check(df):
    assert past_changes(lam, df, CUT) == 0.0


def test_mutant_quantile_whole_sample_is_caught(df, ref):
    mod = mut_quantile_whole()
    assert np.abs(mod._mult(df, True) - ref).max() > 1e-6          # эталон ловит
    assert past_changes(mod, df, CUT) > 1e-9                       # PIT-проверка ловит: будущее меняет прошлое


def test_mutant_mbar_median_is_caught(df, ref):
    mod = mut_median_mbar()
    assert np.abs(mod._mult(df, True) - ref).max() > 1e-6          # m̄ медианой ≠ среднего на скошенной выборке


def test_mutants_do_not_leak_into_modules_or_lam():
    mut_quantile_whole(), mut_median_mbar()
    assert "lam_mutant_copy" not in sys.modules and lam._mult.__module__ == lam.__name__
    assert Path(lam.__file__).read_text() == SRC
