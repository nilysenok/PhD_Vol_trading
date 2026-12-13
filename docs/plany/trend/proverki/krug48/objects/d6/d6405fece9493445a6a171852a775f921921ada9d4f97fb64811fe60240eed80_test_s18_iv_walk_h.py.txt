"""IV-SYN, тестировщик: общие помощники для tests/test_s18_iv_walk_*.py. Только синтетика; в data/, docs/, реестр, CHECKPOINT не пишет (№ 145).
Мутанты подкладываются подменой функции во всех модулях, где на неё есть ссылка (стиль импорта автора неизвестен) — путь исполнения остаётся боевым `iv_walk.walk`."""
import sys

import numpy as np
import pandas as pd

from models_v2.s16 import x1_ya_walk as YA
from models_v2.s18 import iv_model as IM
from models_v2.s18 import iv_walk as IW
from models_v2.s18 import r_walk as RW

KINDS = ("IV", "IVC", "IVL", "IVP", "IVF")
LAMS_REF = (1.0, 0.3, 0.1)
K = 3
N = 900          # дней; пул растёт с 1 пары; включение при |P| >= 630


def make(seed=11, n=N, effect=0.25):
    """d — рабочие дни, пара j: (d[j], t_plus[j] = d[j+1]); y = RV/F0 ~ Gamma c E[y|φ] = 1/u*, сильный эффект на φ1, φ2."""
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2016-01-04", periods=n + 1)
    Phi = np.zeros((n, K))
    for j in range(K):
        e = rng.standard_normal(n)
        for t in range(1, n):
            e[t] += 0.9 * e[t - 1]
        Phi[:, j] = 0.1 * e + 2.0 + j
    z = (Phi - Phi.mean(0)) / Phi.std(0)
    u = 1.03 + effect * (z[:, 0] - 0.5 * z[:, 1]) / 2.0
    assert u.min() > 0.3
    y = rng.gamma(30.0, 1.0 / (30.0 * u))
    return dict(y=y, Phi=Phi, d=d[:n], tp=d[1:], n=n)


def run(S, kind, y=None, Phi=None, **kw):
    return IW.walk(S["y"] if y is None else y, S["Phi"] if Phi is None else Phi, kind, S["d"], S["tp"], **kw).reset_index(drop=True)


def month_pos(S):
    """[(a, b)] месяцев по первому торговому дню; пул месяца a — пары 0..a-1 (t_plus[a-1] = d[a] = D)."""
    pos = YA.month_starts(S["d"])
    return list(zip(pos, pos[1:] + [S["n"]]))


def active_months(S, lo=630):
    return [(a, b) for a, b in month_pos(S) if a >= lo]


def patch_everywhere(monkeypatch, orig, new):
    """Заменить `orig` на `new` во всех загруженных модулях проекта, где она лежит под любым именем."""
    n = 0
    for name, mod in list(sys.modules.items()):
        if mod is None or not name.startswith("models_v2"):
            continue
        for k, v in list(vars(mod).items()):
            if v is orig:
                monkeypatch.setattr(mod, k, new)
                n += 1
    assert n > 0, "ссылок на подменяемую функцию не найдено"


def spy_fit(monkeypatch, mutate=None):
    """Записывает (y, X, lam, w) каждого вызова iv_model.fit из прохода; mutate(y, X) -> (y, X) — мутант IVP."""
    calls, orig = [], IM.fit

    def fit(y, X, lam, *a, **k):
        y, X = (np.asarray(y, float), np.asarray(X, float)) if mutate is None else mutate(np.asarray(y, float), np.asarray(X, float))
        w = orig(y, X, lam, *a, **k)
        calls.append(dict(y=y.copy(), X=X.copy(), lam=lam, w=w))
        return w

    patch_everywhere(monkeypatch, orig, fit)
    return calls


def coef_cols(df):
    return [c for c in df.columns if c in ("lam", "a", "n_train", "active") or c.startswith(("theta_", "w_", "G_"))]


def rows_equal(a, b, cols=None):
    cols = list(a.columns) if cols is None else cols
    try:
        pd.testing.assert_frame_equal(a[cols].reset_index(drop=True), b[cols].reset_index(drop=True), check_exact=True)
        return True
    except AssertionError:
        return False


def corrupt(S, a, b):
    """Порча будущего месяца a..b: y пар a.. (t_plus > D) и φ дней >= b; φ дней a+1.. — отдельно."""
    y2 = S["y"].copy()
    y2[a:] = y2[a:] * 37.0 + 5.0
    P2 = S["Phi"].copy()
    P2[b:] = P2[b:] * -3.0 + 11.0
    return y2, P2
