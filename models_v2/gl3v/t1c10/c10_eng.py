"""T1 цикл 10: счёт рядов. h = 22 — цикл шагов `t1.engine.base_forecast` (`diss`, расширяющееся окно, годовое переобучение, свободный член бумаги) на матрице X варианта;
столбец, нулевой на всей обучающей выборке шага, исключается из оценки (его коэффициент 0 по определению) — тогда RS⁺ = RS⁻ или √rkurt = 0 дают FINAL побитно.
h = 5 — как `t1s3.s3_calc.base_forecast` (якорь шага = год), плюс K1 (ln F̂ = ln ŷ + σ̂²/2, σ̂² = Σû²/(n − p), p = наклоны + свободные члены бумаг) и E1 (сумма ln RV^w + ln RV^m).
Функции принимают панель (тесты — на синтетике)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t1 import engine, fit
from models_v2.gl3v.t1s import s_calc
from models_v2.gl3v.t1s3 import s3_calc as C3
from models_v2.gl3v.t1s5 import calc as C5

from . import c10_feat as F, c10_spec as S

frame = s_calc.frame


def kept(Xtr: np.ndarray) -> np.ndarray:
    """Столбцы, не равные нулю на всей обучающей выборке шага."""
    return np.abs(Xtr).max(axis=0) > 0


def forecast22(p: pd.DataFrame, X: np.ndarray, ok: np.ndarray, scope: str, h: int = S.H22, drop_zero: bool = True) -> pd.DataFrame:
    """Прогнозы ln ŷ шагов 2016…: столбцы date, ticker, step, tp, y, lnf, n_train (как у `engine.base_forecast`)."""
    cfg = F.CFG
    pr, tk, rows, coefs = data.pairs(p, h), p["ticker"].to_numpy(), [], []
    for y in [2016] + list(wf.STEPS[scope]):
        st = wf.split(pr, y, 0, cfg["rule"], cfg["freq"], cfg["window"], 0)
        te = st.test
        if not len(te):
            continue
        tr, _ = engine._train_idx(cfg, st, pr, None, y)
        tr = tr[ok[tr]]
        k = kept(X[tr]) if drop_zero else np.ones(X.shape[1], bool)
        Xt, Xe = (X[tr], X[te]) if k.all() else (X[tr][:, k], X[te][:, k])
        mod = fit.fit(Xt, np.log(pr.loc[tr, "y"].to_numpy() + 1e-10), tk[tr], cfg["het"], None)
        assert ok[te].all(), "в тесте есть строки с неполными окнами"
        b = np.zeros(X.shape[1])
        b[k] = next(iter(mod["t"].values()))[0]  # общие наклоны модели «свободный член бумаги»; исключённый столбец — 0
        coefs.append({"step": y, "n_train": len(tr)} | {f"b{i}": float(v) for i, v in enumerate(b)})
        rows.append(pd.DataFrame({"date": pr.loc[te, "date"].to_numpy(), "ticker": tk[te], "step": y, "tp": pr.loc[te, "tp"].to_numpy(), "y": pr.loc[te, "y"].to_numpy(),
                                  "lnf": fit.predict(mod, Xe, tk[te]), "n_train": len(tr)}))
    out = pd.concat(rows, ignore_index=True)
    out.attrs["coef"] = coefs
    return out


def b0_frame(scope: str) -> pd.DataFrame:
    """Кадр B0 = FINAL h22, КЛ0, шаги 2017…LAST_YEAR — путь `t1.engine` (панель `engine.panel(scope)`)."""
    fr = engine.base_forecast(F.CFG, S.H22, scope)
    return frame(fr[fr["date"].dt.year <= S.LAST_YEAR].reset_index(drop=True))


def series22(p: pd.DataFrame, variant: str, scope: str) -> pd.DataFrame:
    """Кадр (date, ticker, rv, f, tp) варианта h = 22, КЛ0, шаги ≤ LAST_YEAR."""
    X, ok = F.build22(p, variant)
    fr = forecast22(p, X, ok, scope)
    out = frame(fr[fr["date"].dt.year <= S.LAST_YEAR].reset_index(drop=True))
    out.attrs["coef"] = fr.attrs["coef"]  # наклоны по шагам (для таблицы коэффициентов)
    return out


def resid_var(res: np.ndarray, n_par: int) -> float:
    return float((np.asarray(res) ** 2).sum() / (len(res) - n_par))


def x5(p: pd.DataFrame, sp: S.H5Spec) -> tuple:
    X, ok = C3.x_of(p, sp.regs)
    return (C5.combine_wm(X, sp.regs) if sp.wm else X), ok


def forecast5(p: pd.DataFrame, sp: S.H5Spec, scope: str, h: int = S.H5) -> pd.DataFrame:
    """Прогнозы ln ŷ шагов 2016…; модель шага Y — пары года < Y − 1; при sp.sig — прибавка σ̂²/2 (K1). Столбцы как у `forecast22`, плюс s2."""
    cfg = engine.cfg_full({"timing": "d0", "jump": "none", "het": sp.het})
    X, ok = x5(p, sp)
    pr, tk, rows = data.pairs(p, h), p["ticker"].to_numpy(), []
    for y in [2016] + list(wf.STEPS[scope]):
        st = wf.split(pr, y, 0, cfg["rule"], cfg["freq"], cfg["window"], 0)
        te = st.test
        if not len(te):
            continue
        tr, _ = engine._train_idx(cfg, st, pr, None, y)
        tr = tr[ok[tr]]
        yt = np.log(pr.loc[tr, "y"].to_numpy() + 1e-10)
        mod = fit.fit(X[tr], yt, tk[tr], cfg["het"], None)
        s2 = resid_var(yt - fit.predict(mod, X[tr], tk[tr]), X.shape[1] + (len(np.unique(tk[tr])) if sp.het == "fe" else 1))
        assert ok[te].all(), "в тесте есть строки с неполными окнами"
        lnf = fit.predict(mod, X[te], tk[te])
        rows.append(pd.DataFrame({"date": pr.loc[te, "date"].to_numpy(), "ticker": tk[te], "step": y, "tp": pr.loc[te, "tp"].to_numpy(), "y": pr.loc[te, "y"].to_numpy(),
                                  "lnf": lnf + s2 / 2 if sp.sig else lnf, "n_train": len(tr), "s2": s2}))
    return pd.concat(rows, ignore_index=True)


def series5(p: pd.DataFrame, sp: S.H5Spec, scope: str) -> pd.DataFrame:
    fr = forecast5(p, sp, scope)
    return frame(fr[fr["date"].dt.year <= S.LAST_YEAR].reset_index(drop=True))
