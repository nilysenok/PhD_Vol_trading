"""HARJ-K3, инструменты тестов: синтетическая панель той же формы, что `data.load` (17 бумаг, столбцы скачков как в данных: J^ann = √(252J), лаги — сдвиг строк бумаги), точная модель с известным ответом,
мутанты — копия модуля с одной подложенной правкой (исполняется в памяти, на диск не пишется; `harj_h1.kit.load_mutant`). Тестов в файле нет."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.harj_h1.kit import load_mutant  # noqa: F401
from models_v2.gl3v.harj_k3 import k3_spec as S

EPS = 1e-10
PKG = "models_v2.gl3v.harj_k3"


def _truth(k: int) -> tuple:
    beta = np.array([0.30, 0.22, 0.18]) + 0.02 * (k % 5) - 0.01 * (k % 3)
    gamma = np.array([0.020, -0.010, 0.015, -0.012, 0.008]) * (1 + 0.1 * (k % 4))
    return beta, gamma


def raw_panel(seed: int = 1, start: str = "2014-06-09", end: str = "2026-02-27", exact: bool = False, scale: bool = False, defect: tuple | None = None, spike: tuple | None = None) -> pd.DataFrame:
    """Сырые столбцы: date, ticker, rv, close, jump (+ jump_annualized, лаги). exact — rv_{t+1} строго по модели S1 с СВОИМИ коэффициентами бумаги (известный ответ); иначе логнормальный AR(1).
    defect = (бумага, дата): RV дня ×10⁴ и цена ×107 с этого дня; spike = (бумага, дата): RV ×60 на 4 дня (прогноз в уровнях выходит из диапазона обучения)."""
    rng, days, rows = np.random.default_rng(seed), pd.bdate_range(start, end), []
    for k, t in enumerate(S.TICKERS):
        n = len(days)
        J = np.exp(rng.uniform(-14, -9, n)) * (rng.random(n) > 0.2)  # 20 % нулей: ln J и ln J^ann не коллинеарны
        lag = lambda a, m: np.concatenate([np.full(m, np.nan), a[:-m]])  # noqa: E731
        Jc = np.column_stack([J, np.sqrt(252 * J), lag(J, 1), lag(J, 5), lag(J, 22)])
        rv = np.exp(rng.normal(-9, 0.3, n))
        if exact:
            beta, gamma = _truth(k)
            lnJ = np.log(np.clip(np.nan_to_num(Jc), EPS, None))
            alpha = (1 - beta.sum()) * (-9) - (gamma * lnJ[22:].mean(0)).sum() + 0.05 * k
            for i in range(22, n - 1):
                x = np.log([rv[i], rv[i - 4:i + 1].mean(), rv[i - 21:i + 1].mean()])
                rv[i + 1] = np.exp(alpha + beta @ x + gamma @ lnJ[i]) - EPS
        else:
            z = np.zeros(n)
            for i in range(1, n):
                z[i] = 0.8 * z[i - 1] + 0.4 * rng.standard_normal()
            rv = 1e-4 * np.exp(z) * (10 ** (k / 6) if scale else 1.0)
        close = 10 * np.exp(np.cumsum(0.005 * rng.standard_normal(n)))
        if defect and defect[0] == t:
            j = int(np.searchsorted(days, pd.Timestamp(defect[1])))
            rv[j] *= 1e4
            close[j:] *= 107.0
        if spike and spike[0] == t:
            j = int(np.searchsorted(days, pd.Timestamp(spike[1])))
            rv[j:j + 4] *= 60.0
        rows.append(pd.DataFrame({"date": days, "ticker": t, "rv": rv, "close": close, "jump": J, "jump_annualized": Jc[:, 1], "jump_lag1": Jc[:, 2], "jump_lag5": Jc[:, 3], "jump_lag22": Jc[:, 4]}))
    return pd.concat(rows, ignore_index=True)


def prep(raw: pd.DataFrame, scope: str) -> pd.DataFrame:
    """Как `data.load` + `k3_dvizhok.load_panel`: отсечка scope ДО целей, цели, затем отсечка ≤ 31.12.2025."""
    p = raw[raw["date"] <= data.CUT[scope]].sort_values(["ticker", "date"]).reset_index(drop=True)
    p = data._add_targets(p)
    return p[p["date"] <= pd.Timestamp(S.LAST_DATE)].reset_index(drop=True)


def killed(check, *args, **kw) -> bool:
    """Тест-проверка `check` обязана упасть на мутанте (AssertionError, отказ допуска, защита закрытости или SystemExit порядка)."""
    try:
        check(*args, **kw)
    except (AssertionError, SystemExit, Exception):  # noqa: B014
        return True
    return False
