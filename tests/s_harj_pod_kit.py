"""HARJ-POD, инструменты тестов (тестов в файле нет): синтетическая панель с ИЗВЕСТНЫМ ответом — цель строки точно равна степенной (λ) линейной функции признаков клетки, у каждой бумаги свои коэффициенты;
признаки считаются здесь же независимо от движка (кумулятивные суммы). `alt(date, tp)` — второй закон (другие коэффициенты) для выбранных пар: по нему видно, какие пары попали в обучение."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_h1.kit import load_mutant  # noqa: F401
from models_v2.gl3v.harj_pod import pd_spec as S
from models_v2.gl3v.t1 import feat

TOL = 1e-6


def coef(k: int, nj: int, alt: bool = False) -> tuple:
    a, b = 0.02 + 0.003 * (k % 5), np.array([0.30, 0.22, 0.18]) + 0.02 * (k % 5) - 0.01 * (k % 3)
    g = np.array([0.020, -0.010, 0.015, -0.012, 0.008])[:nj] * (1 + 0.1 * (k % 4))
    return (a + 0.05, 0.5 * b + 0.1, -g) if alt else (a, b, g)


def tr(x, lam: float) -> np.ndarray:
    return np.log(np.clip(x, 1e-10, None)) if lam == 0 else np.asarray(x) ** lam


def mean_rows(rv: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Среднее строк t−lo…t−hi (lo ≥ hi) — кумулятивные суммы, независимо от движка."""
    cs, out = np.concatenate([[0.0], np.cumsum(rv)]), np.full(len(rv), np.nan)
    t = np.arange(lo, len(rv))
    out[t] = (cs[t - hi + 1] - cs[t - lo]) / (lo - hi + 1)
    return out


def regressors(rv: np.ndarray, nov: bool) -> np.ndarray:
    return np.column_stack([rv, mean_rows(rv, 4, 1), mean_rows(rv, 21, 5)] if nov else [rv, mean_rows(rv, 4, 0), mean_rows(rv, 21, 0)])


def panel(lam: float, jcols=("jump", "jump_annualized", "jump_lag1", "jump_lag5", "jump_lag22"), nov: bool = False, alt=None, end: str = "2019-12-31", seed: int = 11, spike: tuple | None = None, tickers=None) -> pd.DataFrame:
    """17 бумаг, рабочие дни 09.06.2014–`end`; y{h} = (α + β·(RV^d,w,m)^λ + γ·(скачки)^λ)^(1/λ) (λ = 0: exp). spike = (бумага, дата): RV ×60 на 4 дня."""
    rng, days, parts = np.random.default_rng(seed), pd.bdate_range("2014-06-09", end), []
    for k, t in enumerate(tickers or S.TICKERS):
        n = len(days)
        rv, J = np.exp(rng.uniform(np.log(1e-4), np.log(4e-3), n)), {c: rng.uniform(1e-5, 1e-3, n) for c in feat.JB}
        if spike and spike[0] == t:
            j = int(np.searchsorted(days, pd.Timestamp(spike[1])))
            rv[j:j + 4] *= 60.0
        d = pd.DataFrame({"date": days, "ticker": t, "rv": rv, "close": 100.0, **J})
        Xr, Jm = tr(regressors(rv, nov), lam), tr(np.column_stack([J[c] for c in jcols]) if jcols else np.zeros((n, 0)), lam)
        for h in S.HORIZONS:
            tp = pd.Series(days).shift(-h)
            B = alt(days, tp.to_numpy()) if alt else np.zeros(n, bool)
            with np.errstate(all="ignore"):  # первые 21 строка без полных окон — NaN
                za, zb = [Xr @ c[1] + Jm @ c[2] + c[0] for c in (coef(k, len(jcols)), coef(k, len(jcols), True))]
            z = np.where(B, zb, za)
            y = np.exp(z) if lam == 0 else np.where(z > 0, np.abs(z) ** (1.0 / lam), np.nan)
            y = np.where(tp.notna().to_numpy(), y, np.nan)
            d[f"y{h}"], d[f"yc{h}"], d[f"tp{h}"] = y, y, tp.to_numpy()
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def cell(lam, skachki: str = "5", okna: str = "per", okno="ras", per: str = "12", cid: str = "T.x") -> S.Cell:
    return S.parse_cell(dict(id=cid, forma=str(lam), skachki=skachki, okna=okna, okno_let=str(okno), pereocenka=per))


def month_floor(d: pd.Timestamp, years: int = 0, months: int = 0) -> pd.Timestamp:
    k = d.year * 12 + d.month - 1 - 12 * years - months
    return pd.Timestamp(k // 12, k % 12 + 1, 1)


def n_expected(p: pd.DataFrame, c: S.Cell, h: int, t: str, d: pd.Timestamp) -> int:
    """Пар бумаги t в обучении якоря d: дата в [D − 1 год − окно, D − 1 год), окна полны (строка ≥ 21), цель есть. Независимо от движка."""
    q = p[p["ticker"] == t].reset_index(drop=True)
    lo = None if c.okno_let is None else month_floor(d, 1, int(round(12 * c.okno_let)))
    m = (q["date"] < month_floor(d, 1)) & (np.arange(len(q)) >= 21) & q[f"y{h}"].notna()
    return int((m & (q["date"] >= lo)).sum() if lo is not None else m.sum())


def check_exact(E, p: pd.DataFrame, c: S.Cell, h: int = 5, scope: str = "dev") -> pd.DataFrame:
    """Прогноз клетки совпадает с фактом (до 1e-6) на всех строках без замены фильтром; замен меньше 5 %."""
    fr, info = E.forecast(p, c, h, scope)
    ok = ~fr["repl"].to_numpy()
    assert len(fr) > 5000 and ok.mean() > 0.95, f"строк {len(fr)}, без замены {ok.mean():.3f}"
    rel = np.abs(fr["f"].to_numpy()[ok] / fr["rv"].to_numpy()[ok] - 1.0).max()
    assert rel < TOL, f"{c.id}: прогноз ≠ факту, max отн. расхождение {rel:.2e}"
    return fr


def load_mutant2(mod_name: str, edits: list, tag: str):
    """Мутант с несколькими заменами (каждая — ровно одно вхождение): нужен, когда защита модуля продублирована и мутант должен обойти обе."""
    import importlib
    import importlib.util
    from pathlib import Path

    mod = importlib.import_module(mod_name)
    src = Path(mod.__file__).read_text(encoding="utf-8")
    for old, new in edits:
        if src.count(old) != 1:
            raise AssertionError(f"мутация {tag}: фрагмент встречается {src.count(old)} раз в {mod_name}")
        src = src.replace(old, new)
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader(f"{mod_name}__mut_{tag}", loader=None))
    m.__package__, m.__file__ = mod.__package__, mod.__file__
    exec(compile(src, mod.__file__, "exec"), m.__dict__)
    return m


def killed(check, *args, **kw) -> bool:
    """Проверка обязана упасть на мутанте (любое исключение: утверждение, защита закрытости, отказ порядка)."""
    try:
        check(*args, **kw)
    except Exception:  # noqa: BLE001
        return True
    return False
