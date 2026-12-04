"""HARJ H5: движок ступеней. Цикл шагов — как `upr11.harj` (расширяющееся окно `diss`, МНК sklearn / lstsq, якоря `t1s5.calc.anchor`, обучение — пары с датой ≤ 31.12.(a − 2)).
Добавлено сверх закрытых модулей: форма регрессии lvl / sqrt (уровни и корень, ABD 2007) с фильтром невменяемости объявленного вида; σ̂² при свободных членах бумаг (p = наклоны + бумаги, как `t1c10.c10_eng`).
Фильтр 1а/1б: прогноз вне [min, max] цели обучающей выборки СВОЕГО якоря (в шкале формы) заменяется средним той же выборки; число замен пишется. У ln фильтра нет.
Функции принимают панель; `years` — годы прогноза (тесты на синтетике)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t1 import engine as T1E, feat, fit
from models_v2.gl3v.t1s3 import s3_calc as C3
from models_v2.gl3v.t1s5 import calc as C5
from models_v2.gl3v.upr11 import harj as H11

from . import spec as S

LAST = pd.Timestamp(S.LAST_DATE)


class Beyond2025(Exception):
    """В кадре есть дата позже 31.12.2025: выборка 2026 не открывается."""


class NotPositive(Exception):
    """Прогноз после фильтра не конечен или ≤ 0: ступень не допускается (карточка, допуск п. 4)."""


def guard_dates(df: pd.DataFrame, col: str = "date") -> pd.DataFrame:
    if len(df) and pd.to_datetime(df[col]).max() > LAST:
        raise Beyond2025(f"дата {pd.to_datetime(df[col]).max().date()} позже {S.LAST_DATE}")
    return df


def design(p: pd.DataFrame, forma: str, rv: str) -> tuple:
    """(X, ok): ln — `t1s3.x_of` (ln RV^d, ln RV^w, ln RV^m, ln J), блок RV собирает `upr11.harj.combine` (dwm | d_wm | sum), скачок — последний столбец, как в `upr11.harj.x_of`;
    lvl / sqrt — d, w, m, J в уровнях / корнях (RV с подстановкой Д4, J_t как есть), только раздельные d, w, m. ok — полные окна d, w, m."""
    if forma == "ln":
        X, ok = C3.x_of(p, ("d", "w", "m", "J0"))
        return np.column_stack([H11.combine(X[:, 0], X[:, 1], X[:, 2], rv), X[:, 3]]), ok
    if rv != "dwm":
        raise ValueError("общий наклон определён только для ln-формы")
    d, w, m = feat.rv_block(p, "d0")
    raw = np.column_stack([d, w, m])
    J = p["jump"].to_numpy(float)
    ok = np.isfinite(raw).all(axis=1)
    if not np.isfinite(J).all() or (J < 0).any():
        raise ValueError("скачок J_t: нечисло или отрицательное значение")
    X = np.column_stack([raw, J])
    return (np.sqrt(np.where(np.isfinite(X), X, 0.0)) if forma == "sqrt" else X), ok


def target(forma: str, y) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    return {"lvl": lambda: y, "sqrt": lambda: np.sqrt(y), "ln": lambda: np.log(y + 1e-10)}[forma]()


def clamp(yhat: np.ndarray, lo: float, hi: float, mu: float) -> tuple:
    """Фильтр невменяемости: вне [lo, hi] или не число → mu (среднее цели обучающей выборки своего якоря). Возвращает (прогноз, маска замен)."""
    bad = ~np.isfinite(yhat) | (yhat < lo) | (yhat > hi)
    return np.where(bad, mu, yhat), bad


def fit_anchor(X: np.ndarray, yt: np.ndarray, tk: np.ndarray, het: str, sig: bool) -> tuple:
    """(модель, σ̂²): МНК по обучающим строкам якоря; σ̂² = Σû²/(n − p), p = наклоны + свободные члены (1 или число бумаг обучения) — только если sig."""
    mod = fit.fit(X, yt, tk, het, None)
    s2 = 0.0
    if sig:
        n_par = X.shape[1] + (len(np.unique(tk)) if het == "fe" else 1)
        s2 = C5.resid_var(yt - fit.predict(mod, X, tk), n_par)
    return mod, s2


def pit_problems(p: pd.DataFrame, k: int, h: int = S.H, years=S.FULL_YEARS) -> list:
    """Обучающие пары каждого якоря: дата ≤ 31.12.(a − 2) и цель t⁺ < 1 января года a. `train_rows` берётся по имени модуля (подмена видна)."""
    pr, bad = data.pairs(p, h), []
    cfg = T1E.cfg_full({"timing": "d0", "jump": "none", "het": "pool"})
    for a in H11.anchors_in(k, tuple(years)):
        tr, _ = H11.train_rows(pr, cfg, a)
        if not len(tr):
            bad.append(f"якорь {a}: нет обучающих пар")
        elif pr.loc[tr, "tp"].max() >= pd.Timestamp(a, 1, 1) or pr.loc[tr, "date"].max() > pd.Timestamp(a - 2, 12, 31):
            bad.append(f"якорь {a}: в обучении цель t⁺ {pr.loc[tr, 'tp'].max().date()} (граница — 1 января {a})")
    return bad


def forecast(p: pd.DataFrame, forma: str, het: str, rv: str, sig: bool, k: int, years, h: int = S.H, check_pit: bool = True) -> pd.DataFrame:
    """Прогнозы шагов `years`: date, ticker, step, tp, y, z (ln ŷ без σ̂²/2 у ln; ŷ после фильтра в шкале формы у lvl / sqrt), n_train, s2, repl (замена фильтром)."""
    if check_pit:
        bad = pit_problems(p, k, h, years)
        if bad:
            raise SystemExit(f"{forma}/{het}/k={k}: «закрыто + 1»: {bad}")
    cfg = T1E.cfg_full({"timing": "d0", "jump": "none", "het": het})
    X, ok = design(p, forma, rv)
    pr, tk, cache, rows = data.pairs(p, h), p["ticker"].to_numpy(), {}, []
    for y in years:
        te = wf.split(pr, y, 0, cfg["rule"], cfg["freq"], cfg["window"], 0).test
        if not len(te):
            continue
        a = C5.anchor(y, k)
        if a not in cache:
            tr, _ = H11.train_rows(pr, cfg, a)
            tr = tr[ok[tr]]
            yt = target(forma, pr.loc[tr, "y"].to_numpy())
            mod, s2 = fit_anchor(X[tr], yt, tk[tr], het, sig)
            cache[a] = (mod, s2, len(tr), (float(yt.min()), float(yt.max()), float(yt.mean())))
        mod, s2, n_tr, (lo, hi, mu) = cache[a]
        assert ok[te].all(), "в тесте есть строки с неполными окнами"
        z = fit.predict(mod, X[te], tk[te])
        z, repl = (z, np.zeros(len(te), bool)) if forma == "ln" else clamp(z, lo, hi, mu)
        rows.append(pd.DataFrame({"date": pr.loc[te, "date"].to_numpy(), "ticker": tk[te], "step": y, "tp": pr.loc[te, "tp"].to_numpy(), "y": pr.loc[te, "y"].to_numpy(),
                                  "z": z, "n_train": n_tr, "s2": s2, "repl": repl}))
    return pd.concat(rows, ignore_index=True)


def frame(fr: pd.DataFrame, forma: str, sig: bool) -> pd.DataFrame:
    """Кадр оценки (date, ticker, rv, f, tp, repl), шаги ≤ 2025. ln: f = clip(exp(z + σ̂²/2 при sig)) как `t1s3.frame`; lvl: f = ŷ; sqrt: f = ŷ²; f ≤ 0 или не число — NotPositive."""
    fr = fr[fr["date"].dt.year <= LAST.year].reset_index(drop=True)
    d = fr[fr["date"].dt.year >= 2017]
    if forma == "ln":
        out = H11.frame(fr.assign(lnf=fr["z"] + fr["s2"] / 2 if sig else fr["z"]))
        out["repl"] = d["repl"].to_numpy()
        return out
    f = d["z"].to_numpy() if forma == "lvl" else d["z"].to_numpy() ** 2
    if not (np.isfinite(f).all() and (f > 0).all()):
        raise NotPositive(f"{forma}: прогноз не конечен или ≤ 0 после фильтра ({int((~(f > 0)).sum())} строк)")
    return pd.DataFrame({"date": d["date"], "ticker": d["ticker"], "rv": d["y"], "f": f, "tp": d["tp"], "repl": d["repl"]}).reset_index(drop=True)
