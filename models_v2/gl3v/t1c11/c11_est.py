"""T1 цикл 11 (h = 22): оценщики кандидатов на матрице J1b и цикл шагов (карточка, разд. 1–2). Функции принимают панель (тесты — на синтетике).

Шаг Y: обучающий пул — `diss` (год даты < Y − 1, как FINAL) или `closed` (t⁺ ≤ 31.12.(Y−1), как DIR22); оценщик — функция `fn(Xtr, yl, yr, tk, dts, Xte, tke, **kw)` → (ln F тестовых строк, info).
Прогноз всегда через `t1.fit.predict` (одна арифметика с FINAL — вложения побитно). `level`, `clip_q`, `groups_of` — точки подмены для тестов-мутантов."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t1 import fit
from models_v2.gl3v.t1s import s_calc

from . import c11_spec as S

frame = s_calc.frame
RULE = {"diss": "diss", "closed": "purged"}


def guard(p: pd.DataFrame, scope: str) -> None:
    """Панель dev не содержит дат позже 31.12.2021 (мутант «панель по full»)."""
    if scope == "dev" and p["date"].max() > S.DEV_END:
        raise ValueError("панель dev содержит даты позже 31.12.2021")


def clip_q(r: np.ndarray, q: float) -> np.ndarray:
    """Отношения, обрезанные сверху на квантиле q тех же отношений (пул шага)."""
    return np.minimum(r, np.quantile(r, q))


def level(yr: np.ndarray, lnf: np.ndarray, tk: np.ndarray, q: float = S.Q_CLIP) -> float:
    """ln c_Y: взвешенное (1/n бумаги) среднее обрезанных отношений y/F по обучающему пулу (внутривыборочное, как `cal` в `diag/e2_h22agg.py`)."""
    w = 1.0 / pd.Series(tk).map(pd.Series(tk).value_counts()).to_numpy()
    r = yr / np.exp(lnf)
    ok = np.isfinite(r)
    r, w = clip_q(r[ok], q), w[ok]
    return float(np.log((w * r).sum() / w.sum()))


def _mod(coef: np.ndarray, icpt: dict) -> dict:
    return {"het": "fe", "pool": (np.zeros(len(coef)), 0.0), "t": {t: (coef, float(a)) for t, a in icpt.items()}}


def _need(tk_te: np.ndarray, known) -> None:
    miss = set(np.unique(tk_te)) - set(known)
    if miss:
        raise ValueError(f"бумаги теста без параметров в обучающем пуле: {sorted(miss)}")


def f_ols(Xtr, yl, yr, tk, dts, Xte, tke, lev: bool = False, q: float = S.Q_CLIP):
    """МНК с общими наклонами и свободным членом бумаги (как FINAL); lev — внутривыборочный уровень c_Y (D1, JL). lev=False — D0 / J1b."""
    mod = fit.fit(Xtr, yl, tk, "fe", None)
    out = fit.predict(mod, Xte, tke)
    if lev:
        out = out + level(yr, fit.predict(mod, Xtr, tk), tk, q)
    return out, {"b": next(iter(mod["t"].values()))[0]}


def f_p3(Xtr, yl, yr, tk, dts, Xte, tke, n_i=S.N_I):
    """Наклоны — МНК-FE на всём пуле; свободный член бумаги — среднее остатка ln y − x′β по последним n_i парам бумаги (None — по всем; < 252 пар — как МНК-FE)."""
    mod = fit.fit(Xtr, yl, tk, "fe", None)
    b = next(iter(mod["t"].values()))[0]
    a = {}
    for t in np.unique(tk):
        ix = np.where(tk == t)[0]
        ix = ix[np.argsort(dts[ix], kind="stable")]
        k = ix if n_i is None else ix[-int(n_i):]
        a[t] = float(np.mean(yl[k] - Xtr[k] @ b)) if len(ix) >= 252 else mod["t"][t][1]
    _need(tke, a)
    return fit.predict(_mod(b, a), Xte, tke), {"b": b}


def groups_of(yl: np.ndarray, tk: np.ndarray, n_groups: int) -> dict:
    """Группа бумаги: терцили (квантили при n_groups ≠ 3) среднего ln y бумаги по обучающим парам шага."""
    ts = np.unique(tk)
    m = np.array([yl[tk == t].mean() for t in ts])
    g = np.searchsorted(np.quantile(m, np.linspace(0, 1, n_groups + 1)[1:-1]), m, side="right")
    return dict(zip(ts, g))


def f_g3(Xtr, yl, yr, tk, dts, Xte, tke, n_groups: int = S.N_GROUPS):
    """Общие наклоны, свободный член группы бумаг (группы PIT по обучающим парам)."""
    gm = groups_of(yl, tk, n_groups)
    _need(tke, gm)
    gi = np.array([gm[t] for t in tk])
    Z = np.hstack([Xtr, (gi[:, None] == np.arange(n_groups)[None, :]).astype(float)])
    th, *_ = np.linalg.lstsq(Z, yl, rcond=None)
    p = Xtr.shape[1]
    a = {t: th[p + g] for t, g in gm.items()}
    return fit.predict(_mod(th[:p], a), Xte, tke), {"b": th[:p]}


def f_q1(Xtr, yl, yr, tk, dts, Xte, tke, q: float = S.Q_CLIP, maxit: int = S.MAXIT, tol: float = S.TOL_IT):
    """QLIKE (гамма-GLM, лог-связь), Fisher scoring с обрезкой отношений: z = m + min(y/μ, Q_q) − 1, θ ← lstsq(Z, z); старт — МНК; maxit = 0 — МНК (= J1b)."""
    ts = np.unique(tk)
    Z = np.hstack([Xtr, (tk[:, None] == ts[None, :]).astype(float)])
    th, *_ = np.linalg.lstsq(Z, yl, rcond=None)
    for _ in range(maxit):
        m = Z @ th
        z = m + clip_q(yr / np.exp(m), q) - 1.0
        new, *_ = np.linalg.lstsq(Z, z, rcond=None)
        done = np.abs(new - th).max() < tol
        th = new
        if done:
            break
    p = Xtr.shape[1]
    return fit.predict(_mod(th[:p], dict(zip(ts, th[p:]))), Xte, tke), {"b": th[:p]}


def forecast(p: pd.DataFrame, X: np.ndarray, ok: np.ndarray, scope: str, rule: str, fn, **kw) -> pd.DataFrame:
    """Кадр (date, ticker, rv, f, tp) шагов 2016…LAST_YEAR (2016 — прогрев, в кадр не входит); атрибут `coef` — наклоны по шагам."""
    guard(p, scope)
    pr, tk, dts, rows, coefs = data.pairs(p, S.H), p["ticker"].to_numpy(), p["date"].to_numpy(), [], []
    for y in [2016] + list(wf.STEPS[scope]):
        st = wf.split(pr, y, 0, RULE[rule], "Y", None, 0)
        te = st.test
        if not len(te):
            continue
        tr = st.train[ok[st.train]]
        yr = pr.loc[tr, "y"].to_numpy()
        lnf, info = fn(X[tr], np.log(yr + 1e-10), yr, tk[tr], dts[tr], X[te], tk[te], **kw)
        assert ok[te].all(), "в тесте есть строки с неполными окнами"
        coefs.append({"step": y, "n_train": len(tr)} | {f"b{i}": float(v) for i, v in enumerate(info["b"])})
        rows.append(pd.DataFrame({"date": pr.loc[te, "date"].to_numpy(), "ticker": tk[te], "step": y, "tp": pr.loc[te, "tp"].to_numpy(), "y": pr.loc[te, "y"].to_numpy(), "lnf": lnf}))
    out = pd.concat(rows, ignore_index=True)
    res = frame(out[out["date"].dt.year <= S.LAST_YEAR].reset_index(drop=True))
    res.attrs["coef"] = coefs
    return res


SPEC = {"D0": ("closed", f_ols, {}), "D1": ("closed", f_ols, {"lev": True}), "JL": ("diss", f_ols, {"lev": True}), "J1b": ("diss", f_ols, {}), "P3": ("closed", f_p3, {}),
        "G3": ("diss", f_g3, {}), "Q1": ("diss", f_q1, {})}


def series(p: pd.DataFrame, name: str, scope: str, **kw) -> pd.DataFrame:
    """Ряд кандидата `name` (матрица J1b); kw подменяет гиперпараметры (плато, вложения)."""
    from models_v2.gl3v.t1c10 import c10_feat as F  # матрица J1b — код цикла 10 (только чтение)
    X, ok = F.build22(p, "J1b")
    rule, fn, base_kw = SPEC[name]
    return forecast(p, X, ok, scope, rule, fn, **(base_kw | kw))
