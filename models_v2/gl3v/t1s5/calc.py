"""T1S5: расчёт рядов кандидатов (карточка `RAZBOR_9/LIST_HJ1.md`). Цикл шагов — как `t1s3.s3_calc.base_forecast` / `t1s2.s2_calc`: `diss`, МНК sklearn, ln(y + 1e-10);
добавлено: K1 — прибавка σ̂²/2 к ln-прогнозу (σ̂² — остаточная дисперсия той же МНК-оценки якоря, ddof = n − p); E1 — один коэффициент у ln RV^w + ln RV^m;
расписание якорей 2017, 2017 + k, … до 2025 включительно. При sig = False, wm = False, k = 2 прогноз совпадает с `T1s4.R1.KL0` побитно."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t1 import engine, fit
from models_v2.gl3v.t1s3 import s3_calc as C3

from . import spec as S

panel, frame, calibrate, select = C3.panel, C3.frame, C3.calibrate, C3.select


def anchor(y: int, k: int) -> int:
    """Год шага, чьей моделью прогнозируется год y: 2017, 2017 + k, …; прогрев 2016 — сам себе; 2026 — последним якорем ≤ 2025 (якорем 2026 не бывает)."""
    return y if y < S.ANCHOR0 else S.ANCHOR0 + k * ((min(y, S.LAST_ANCHOR) - S.ANCHOR0) // k)


def resid_var(res: np.ndarray, n_par: int) -> float:
    """σ̂² = Σ û² / (n − p): остатки в ln, ddof = n − p (p — число оцененных коэффициентов вместе со свободным членом)."""
    n = len(res)
    return float((np.asarray(res) ** 2).sum() / (n - n_par))


def combine_wm(X: np.ndarray, regs: tuple) -> np.ndarray:
    """E1: один регрессор ln RV^w + ln RV^m (сумма логарифмов) на месте w; столбец m убирается."""
    iw, im = regs.index("w"), regs.index("m")
    out = X.copy()
    out[:, iw] = X[:, iw] + X[:, im]
    return np.delete(out, im, axis=1)


def x_of(p: pd.DataFrame, sp: S.Spec) -> tuple:
    X, ok = C3.x_of(p, sp.regs)
    return (combine_wm(X, sp.regs) if sp.wm else X), ok


def _model(pr, X, ok, tk, cfg, a: int):
    """Модель якоря a: (модель, число пар обучения, σ̂²). Обучение — пары года < a − 1 (`diss`), строки с полными окнами."""
    st = wf.split(pr, a, 0, cfg["rule"], cfg["freq"], cfg["window"], 0)
    tr, _ = engine._train_idx(cfg, st, pr, None, a)
    tr = tr[ok[tr]]
    yt = np.log(pr.loc[tr, "y"].to_numpy() + 1e-10)
    mod = fit.fit(X[tr], yt, tk[tr], cfg["het"], None)
    s2 = resid_var(yt - fit.predict(mod, X[tr], tk[tr]), X.shape[1] + 1)
    return mod, len(tr), s2


def base_forecast(p: pd.DataFrame, sp: S.Spec, h: int, scope: str) -> pd.DataFrame:
    """Прогнозы ln ŷ всех шагов (с прогревом 2016). Столбцы как у t1s, плюс s2 (σ̂² якоря)."""
    if sp.sig and sp.het != "pool":
        raise ValueError("K1: число параметров σ̂² задано для общего свободного члена")
    cfg = engine.cfg_full({"timing": "d0", "jump": "none", "het": sp.het})
    X, ok = x_of(p, sp)
    pr, tk, cache, rows = data.pairs(p, h), p["ticker"].to_numpy(), {}, []
    for y in [2016] + list(wf.STEPS[scope]):
        te = wf.split(pr, y, 0, cfg["rule"], cfg["freq"], cfg["window"], 0).test
        if not len(te):
            continue
        a = anchor(y, sp.k)
        if a not in cache:
            cache[a] = _model(pr, X, ok, tk, cfg, a)
        mod, n_tr, s2 = cache[a]
        assert ok[te].all(), "в тесте есть строки с неполными окнами"
        lnf = fit.predict(mod, X[te], tk[te])
        rows.append(pd.DataFrame({"date": pr.loc[te, "date"].to_numpy(), "ticker": tk[te], "step": y, "tp": pr.loc[te, "tp"].to_numpy(),
                                  "y": pr.loc[te, "y"].to_numpy(), "lnf": lnf + s2 / 2 if sp.sig else lnf, "n_train": n_tr, "s2": s2}))
    return pd.concat(rows, ignore_index=True)


def series_of(sp: S.Spec, h: int, scope: str) -> pd.DataFrame:
    return frame(base_forecast(panel(scope), sp, h, scope))
