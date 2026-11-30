"""Р7-C12, K12-4: упрощение по (42) и справочные сравнения цикла 12.

Решение — `stat9.simplify` без изменений («функция C8/C9, если есть», карточка разд. 9 K12-1): потеря М17 точечно ≤ 0,5 % и верхняя граница одностороннего 90 % интервала ≤ 1,0 % (процентный блочный бутстрап пула,
`stats.boot_ci`: B = 2000, 90 %). Рядом печатается `upper90_m17` — граница тем же критерием на М17 по бумагам, как в просмотре ARH12 (`a3_hyp.boot_upper`: блок L = h − 1 + ⌈4(T/100)^{2/9}⌉ по датам совместно для всех бумаг,
B = 2000, квантиль 0,9 относительной разности М17); ↺ определения различны по весам (пул наблюдений против бумаг) и длине блока (max(h, 10) против L) — число справочное, решение — первое.
База сравнения — наиболее точная версия (59), (92), а не предыдущий член цепочки (87); `compare` — справочная пара (М17, преимущество, p DM STAT_CARD, SE и MDE), не R1."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c10 import stat10 as S10
from models_v2.gl3v.t4c9 import stat9 as S9

LOSS_MAX, UPPER_MAX, B_BOOT, LEVEL = S9.LOSS_MAX, S9.UPPER_MAX, 2000, 0.9
r1_row, compare, holm = S10.r1_row, S10.compare, S10.holm


def qlike(y, lnf) -> np.ndarray:
    r = np.asarray(y, float) / np.exp(np.asarray(lnf, float))
    return r - np.log(r) - 1.0


def upper90_m17(key: pd.DataFrame, h: int, ln_simple, ln_exact, n_boot: int = B_BOOT, seed: int = 0, level: float = LEVEL) -> float:
    """Справочно: верхняя граница одностороннего 90 % интервала относительной потери М17 простой версии к точной, %, совместный блочный бутстрап по датам (как в просмотре ARH12)."""
    y = key["y"].to_numpy(float)
    la, lb = qlike(y, ln_simple), qlike(y, ln_exact)
    dates = np.sort(key["date"].unique())
    T = len(dates)
    L = h - 1 + int(np.ceil(4 * (T / 100) ** (2 / 9)))
    di = pd.Index(dates).get_indexer(key["date"])
    ut = np.unique(key["ticker"].to_numpy())
    ti = pd.Index(ut).get_indexer(key["ticker"].to_numpy())
    sa, sb, n = (np.zeros((T, len(ut))) for _ in range(3))
    np.add.at(sa, (di, ti), la)
    np.add.at(sb, (di, ti), lb)
    np.add.at(n, (di, ti), 1)
    rng, out, nb = np.random.default_rng(seed), [], int(np.ceil(T / L))
    for _ in range(n_boot):
        st = rng.integers(0, T - L + 1, nb)
        idx = (st[:, None] + np.arange(L)[None, :]).ravel()[:T]
        a, b, c = sa[idx].sum(0), sb[idx].sum(0), n[idx].sum(0)
        ok = c > 0
        out.append((a[ok] / c[ok]).mean() / (b[ok] / c[ok]).mean() - 1)
    return 100 * float(np.quantile(out, level))


def simp(key: pd.DataFrame, h: int, exact, simple) -> dict:
    """(42) простой версии `simple` против точной `exact`: loss_pct, upper90_pct, pass (решающие) и upper90_ref (справочно, М17 по бумагам)."""
    s = S9.simplify(key, h, exact, simple)
    return s | dict(upper90_ref=upper90_m17(key, h, simple, exact))
