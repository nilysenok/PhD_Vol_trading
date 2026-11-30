"""T1S7: расчёт рядов кандидатов (карточка `T1/S7/S7_CARD.md`). Цикл шагов — как `t1s5.calc.base_forecast` (`diss`, расширяющееся окно, МНК sklearn, ln(y + 1e-10), маска полных окон d, w, m):
изменяются только блок RV (E2: сумма трёх ln; G: ln EWMA RV с одним λ) и свободные члены (P: групповые вместо бумажных; состав групп — только из обучающих пар якоря).
При rv = d_wm и het = pool / fe прогноз совпадает с `T1s5.Z.K1E1` (h = 1) и `T1c10.E1` (h = 5) побитно; при ng = 17 группы = бумаги (= fe побитно)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t1 import engine, feat, fit
from models_v2.gl3v.t1s3 import s3_calc as C3
from models_v2.gl3v.t1s5 import calc as C5

from . import spec as S

panel, frame, calibrate = C3.panel, C3.frame, C3.calibrate
REGS = ("d", "w", "m", "J0")  # ln RV^d, ln RV^w, ln RV^m, ln J_t (окна кончаются днём t)


def ewma_rv(p: pd.DataFrame, lam: float) -> np.ndarray:
    """EWMA RV бумаги по строкам с начала данных: Σ λ^k RV_{t−k} / Σ λ^k по k = 0…t − t0 (adjust = True); RV ≤ 0 заменён последним положительным (Д4, как у окон). Только дни ≤ t."""
    s = feat.rv_pos(p)[0]
    return s.groupby(p["ticker"], sort=False).transform(lambda x: x.ewm(alpha=1.0 - lam, adjust=True).mean()).to_numpy()


def x_of(p: pd.DataFrame, sp: S.Spec) -> tuple:
    """Регрессоры варианта и маска пригодных строк (та же, что у основ: полные окна d, w, m)."""
    X, ok = C3.x_of(p, REGS)
    if sp.rv == "d_wm":
        B = C5.combine_wm(X, REGS)  # d, w + m, J
    elif sp.rv == "dwm_sum":
        B = np.column_stack([X[:, 0] + X[:, 1] + X[:, 2], X[:, 3]])
    elif sp.rv == "ewma":
        e = ewma_rv(p, sp.lam)
        assert np.isfinite(e[ok]).all(), "EWMA не определён на строке обучения/теста"
        B = np.column_stack([feat.lg(e), X[:, 3]])
    else:
        raise ValueError(f"rv {sp.rv!r}")
    return (B if sp.jump else B[:, :-1]), ok


def groups(tk: np.ndarray, yl: np.ndarray, ng: int) -> dict:
    """{бумага: метка группы}: бумаги по возрастанию среднего ln y обучающих пар (при равенстве — по имени), разрез подряд на ng групп (`numpy.array_split`);
    метка группы — имя её первой по алфавиту бумаги (при ng = числу бумаг метка = бумага, порядок столбцов как у fe)."""
    t = np.unique(tk)
    mean = np.array([yl[tk == x].mean() for x in t])
    order = np.lexsort((t, mean))
    out = {}
    for part in np.array_split(order, min(ng, len(t))):
        lab = str(min(t[part]))
        out |= {str(t[i]): lab for i in part}
    return out


def _labels(sp: S.Spec, tk: np.ndarray, tr: np.ndarray, yt: np.ndarray) -> np.ndarray:
    """Метки свободных членов всех строк: бумага (fe, pool) или группа (grp, состав — по обучающим парам якоря); бумага вне обучения — «?» (параметры пула)."""
    if sp.het != "grp":
        return tk
    mp = groups(tk[tr], yt, sp.ng)
    return np.array([mp.get(str(t), "?") for t in tk])


def _model(pr, X, ok, tk, cfg, a: int, sp: S.Spec):
    """Модель якоря a: (модель, метки, число пар обучения, σ̂²). Обучение — пары года < a − 1 (`diss`), строки с полными окнами. σ̂² — только при K1."""
    st = wf.split(pr, a, 0, cfg["rule"], cfg["freq"], cfg["window"], 0)
    tr, _ = engine._train_idx(cfg, st, pr, None, a)
    tr = tr[ok[tr]]
    yt = np.log(pr.loc[tr, "y"].to_numpy() + 1e-10)
    lab = _labels(sp, tk, tr, yt)
    mod = fit.fit(X[tr], yt, lab[tr], "fe" if sp.het == "grp" else sp.het, None)
    s2 = C5.resid_var(yt - fit.predict(mod, X[tr], lab[tr]), X.shape[1] + 1) if sp.sig else 0.0
    return mod, lab, len(tr), s2


def forecast(p: pd.DataFrame, sp: S.Spec, scope: str) -> pd.DataFrame:
    """Прогнозы ln ŷ всех шагов (с прогревом 2016). Столбцы как у `t1s5.calc.base_forecast`."""
    if sp.sig and sp.het != "pool":
        raise ValueError("K1: число параметров σ̂² задано для общего свободного члена")
    cfg = engine.cfg_full({"timing": "d0", "jump": "none", "het": "fe" if sp.het == "grp" else sp.het})
    X, ok = x_of(p, sp)
    pr, tk, cache, rows = data.pairs(p, sp.h), p["ticker"].to_numpy(), {}, []
    for y in [2016] + list(wf.STEPS[scope]):
        te = wf.split(pr, y, 0, cfg["rule"], cfg["freq"], cfg["window"], 0).test
        if not len(te):
            continue
        a = C5.anchor(y, sp.k)
        if a not in cache:
            cache[a] = _model(pr, X, ok, tk, cfg, a, sp)
        mod, lab, n_tr, s2 = cache[a]
        assert ok[te].all(), "в тесте есть строки с неполными окнами"
        lnf = fit.predict(mod, X[te], lab[te])
        rows.append(pd.DataFrame({"date": pr.loc[te, "date"].to_numpy(), "ticker": tk[te], "step": y, "tp": pr.loc[te, "tp"].to_numpy(), "y": pr.loc[te, "y"].to_numpy(),
                                  "lnf": lnf + s2 / 2 if sp.sig else lnf, "n_train": n_tr, "s2": s2}))
    return pd.concat(rows, ignore_index=True)


def series_of(sp: S.Spec, scope: str, p: pd.DataFrame | None = None) -> pd.DataFrame:
    """Кадр (date, ticker, rv, f, tp). h = 5 — шаги ≤ 2025 (как `t1c10.c10_eng.series5`); h = 1 — как `t1s5.calc.series_of`."""
    fr = forecast(panel(scope) if p is None else p, sp, scope)
    return frame(fr[fr["date"].dt.year <= S.LAST_ANCHOR].reset_index(drop=True) if sp.h == 5 else fr)


def pick_kl(base: pd.DataFrame, h: int, kls: tuple) -> tuple:
    """Выбор КЛ по (24)/(37) на собственном ряде; только dev: кадр с целью позже 31.12.2021 — отказ (мутант «КЛ по full» не проходит)."""
    if pd.to_datetime(base["tp"]).max() > pd.Timestamp(S.DEV_END):
        raise ValueError("выбор КЛ — только на dev (t⁺ ≤ 31.12.2021)")
    return C3.select(base, h, kls)
