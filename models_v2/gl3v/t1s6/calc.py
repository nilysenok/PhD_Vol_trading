"""T1S6: расчёт ряда Cjg (карточка LIST_HJ5). Цикл шагов — как `t1s3.s3_calc.base_forecast` (`diss`, МНК sklearn, ln(y + 1e-10), переобучение раз в год), но
в регрессоры добавлен уровень бумаги m_{i,t}; свободный член общий. Строка без уровня (< LMIN дней истории) непригодна для обучения и для теста.
level = dummies — m заменён 17 свободными членами (= Cjfe побитно); level = none — уровня нет (= P1 побитно)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t1 import engine, fit
from models_v2.gl3v.t1s3 import s3_calc as C3
from models_v2.gl3v.t1s2 import s2_calc as C2

from . import spec as S

panel, frame, calibrate, select = C3.panel, C3.frame, C3.calibrate, C3.select


def level_m(p: pd.DataFrame, eps: float = S.EPS, lmin: int = S.LMIN) -> np.ndarray:
    """m_{i,t}: среднее ln(RV + ε) по всем дням s ≤ t бумаги с начала данных (расширяющееся, PIT); число дней < lmin — NaN. Будущего нет."""
    ln = pd.Series(np.log(p["rv"].to_numpy(dtype=float) + eps), index=p.index)
    g = ln.groupby(p["ticker"], sort=False)
    n = ln.notna().astype(int).groupby(p["ticker"], sort=False).cumsum()
    return (g.cumsum() / n).where(n >= lmin).to_numpy()


def permute_level(p: pd.DataFrame, m: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Контроль CjgP: внутри каждого календарного года метки бумаг у m переставляются (одна перестановка 17 бумаг на год): значение строки (i, t) — m бумаги π_y(i) на дату t.
    Бумага-партнёр без строки на эту дату — её последнее известное m (ffill назад по времени, будущего нет). Распределение и динамика m сохраняются, привязка к бумаге — нет."""
    tk = np.array(sorted(p["ticker"].unique()))
    wide = pd.DataFrame({"date": p["date"].to_numpy(), "ticker": p["ticker"].to_numpy(), "m": m}).pivot(index="date", columns="ticker", values="m")[list(tk)].ffill()
    out = np.full(len(p), np.nan)
    dates, tick = p["date"].to_numpy(), p["ticker"].to_numpy()
    years = pd.DatetimeIndex(dates).year
    pos = {t: j for j, t in enumerate(tk)}
    col = np.array([pos[t] for t in tick])
    for y in sorted(set(years)):
        perm = rng.permutation(len(tk))
        r = np.flatnonzero(years == y)
        out[r] = wide.reindex(dates[r]).to_numpy()[np.arange(len(r)), perm[col[r]]]
    return out


def x_of(p: pd.DataFrame, level: str, lvl: np.ndarray | None = None) -> tuple:
    """Регрессоры (при level = m первый столбец — m_{i,t}; затем ln RV окон, ln J_t как у Cjfe) и маска пригодных строк."""
    X, ok = C3.x_of(p, S.BASE_REGS)
    if level != "m":
        return X, ok
    lvl = level_m(p) if lvl is None else lvl
    return np.column_stack([lvl, X]), ok & np.isfinite(lvl)


def base_forecast(p: pd.DataFrame, level: str, h: int, scope: str, lvl: np.ndarray | None = None) -> pd.DataFrame:
    """Прогнозы ln ŷ всех шагов. Год теста y прогнозируется моделью шага y, обученной по парам года < y − 1 (диссертация). Столбцы как у t1s3."""
    cfg = engine.cfg_full({"timing": "d0", "jump": "none", "het": S.HET[level]})
    X, ok = x_of(p, level, lvl)
    pr, tk, cache, rows = data.pairs(p, h), p["ticker"].to_numpy(), {}, []
    for y in [2016] + list(wf.STEPS[scope]):
        te = wf.split(pr, y, 0, cfg["rule"], cfg["freq"], cfg["window"], 0).test
        if not len(te):
            continue
        a = C2.anchor(y, 1)
        if a not in cache:
            cache[a] = C2._model(pr, X, ok, tk, cfg, a)
        mod, n_tr = cache[a]
        assert ok[te].all(), "в тесте есть строки с неполными окнами или без уровня"
        rows.append(pd.DataFrame({"date": pr.loc[te, "date"].to_numpy(), "ticker": tk[te], "step": y, "tp": pr.loc[te, "tp"].to_numpy(),
                                  "y": pr.loc[te, "y"].to_numpy(), "lnf": fit.predict(mod, X[te], tk[te]), "n_train": n_tr}))
    return pd.concat(rows, ignore_index=True)


def series_of(level: str, h: int, scope: str, lvl: np.ndarray | None = None) -> pd.DataFrame:
    return frame(base_forecast(panel(scope), level, h, scope, lvl))


def kappa(p: pd.DataFrame, h: int, anchor: int, lvl: np.ndarray | None = None) -> float:
    """Оценка κ (коэффициент при m) модели шага `anchor` на панели p: для тестов известного ответа и отчёта."""
    cfg = engine.cfg_full({"timing": "d0", "jump": "none", "het": "pool"})
    X, ok = x_of(p, "m", lvl)
    pr = data.pairs(p, h)
    mod, _ = C2._model(pr, X, ok, p["ticker"].to_numpy(), cfg, anchor)
    return float(mod["pool"][0][0])
