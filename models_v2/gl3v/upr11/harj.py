"""UPR11: движок HAR-J h1 и h5 для ступеней упрощения. Цикл шагов — `upr8.harj` (расширяющееся окно `diss`, МНК sklearn, ln(y + 1e-10), якоря `t1s5.calc.anchor`), блок RV расширен
двумя формами без недельной / месячной компоненты: d_w (d и w раздельно), sum_dw (один коэффициент у d + w), d (только d). Маска строк `ok` — как у базы (полные окна d, w, m): выборки кандидатов и базы совпадают.
Скачок ln J_t остаётся в каждой ступени (Ж-323, Ж-327): `jump = False` отказ до расчёта. При базовых спецификациях ряд равен `T1s5.Z.K1E1` (h1) и `T1S7.h5.Z.E2P6` (h5) побитно (тесты)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t1 import engine, fit
from models_v2.gl3v.t1s3 import s3_calc as C3
from models_v2.gl3v.t1s5 import calc as C5
from models_v2.gl3v.t1s7 import calc as C7, spec as S7
from models_v2.gl3v.upr8.harj import HSpec, JumpRefused, frame, need_jump, panel  # noqa: F401  (HSpec, JumpRefused — публичные имена листа)

LAST_YEAR = 2025
# длина самого длинного окна признаков RV, торговых дней (мера «окно» (43): d — 1, w — 5, m — 22)
WINDOW = {"dwm": 22, "d_wm": 22, "sum": 22, "w_m": 22, "wm": 22, "d_w": 5, "sum_dw": 5, "d": 1}
SLOPES = {"dwm": 3, "d_wm": 2, "sum": 1, "w_m": 2, "wm": 1, "d_w": 2, "sum_dw": 1, "d": 1}
NAMES = {"dwm": ["d", "w", "m"], "d_wm": ["d", "w+m"], "sum": ["d+w+m"], "w_m": ["w", "m"], "wm": ["w+m"], "d_w": ["d", "w"], "sum_dw": ["d+w"], "d": ["d"]}


def combine(d: np.ndarray, w: np.ndarray, m: np.ndarray, rv: str) -> np.ndarray:
    if rv == "dwm":
        return np.column_stack([d, w, m])
    if rv == "d_wm":
        return np.column_stack([d, w + m])
    if rv == "sum":
        return (d + w + m).reshape(-1, 1)
    if rv == "w_m":
        return np.column_stack([w, m])
    if rv == "wm":
        return (w + m).reshape(-1, 1)
    if rv == "d_w":
        return np.column_stack([d, w])
    if rv == "sum_dw":
        return (d + w).reshape(-1, 1)
    if rv == "d":
        return d.reshape(-1, 1)
    raise ValueError(f"rv {rv!r}")


def x_of(p: pd.DataFrame, sp: HSpec) -> tuple:
    """(X, ok, имена): блок RV + столбец ln J_t (последний). Маска ok — полные окна d, w, m."""
    X, ok = C3.x_of(p, ("d", "w", "m", "J0"))
    B = combine(X[:, 0], X[:, 1], X[:, 2], sp.rv)
    names = list(NAMES[sp.rv])
    if sp.jump:
        B, names = np.column_stack([B, X[:, 3]]), names + ["J"]
    return B, ok, names


def train_rows(pr: pd.DataFrame, cfg: dict, a: int) -> tuple:
    """Обучающие строки якоря a: пары с датой ≤ 31.12.(a − 2) (`diss`), то есть с целью t⁺ не позже начала года a − 1 (и тем более строго раньше первого дня теста года a)."""
    st = wf.split(pr, a, 0, cfg["rule"], cfg["freq"], cfg["window"], 0)
    return engine._train_idx(cfg, st, pr, None, a)


def _model(pr, X, ok, tk, cfg, a: int, s7):
    tr, _ = train_rows(pr, cfg, a)
    tr = tr[ok[tr]]
    yt = np.log(pr.loc[tr, "y"].to_numpy() + 1e-10)
    lab = C7._labels(s7, tk, tr, yt)
    mod = fit.fit(X[tr], yt, lab[tr], "fe" if s7.het == "grp" else s7.het, None)
    s2 = C5.resid_var(yt - fit.predict(mod, X[tr], lab[tr]), X.shape[1] + 1) if s7.sig else 0.0
    return mod, lab, len(tr), s2


def forecast(p: pd.DataFrame, sp: HSpec, scope: str, control: bool = False) -> pd.DataFrame:
    """Прогнозы ln ŷ всех шагов (с прогревом 2016). Столбцы как у `t1s7.calc.forecast`."""
    need_jump(sp, control)
    if sp.sig and sp.het != "pool":
        raise ValueError("K1: число параметров σ̂² задано для общего свободного члена")
    cfg = engine.cfg_full({"timing": "d0", "jump": "none", "het": "fe" if sp.het == "grp" else sp.het})
    X, ok, names = x_of(p, sp)
    assert control or "J" in names, "в матрице нет скачка (Ж-323)"
    s7 = S7.Spec(sp.h, "d_wm", None, sp.het, sp.ng, sp.sig, sp.jump, ("KL0",), sp.k)
    pr, tk, cache, rows = data.pairs(p, sp.h), p["ticker"].to_numpy(), {}, []
    for y in [2016] + list(wf.STEPS[scope]):
        te = wf.split(pr, y, 0, cfg["rule"], cfg["freq"], cfg["window"], 0).test
        if not len(te):
            continue
        a = C5.anchor(y, sp.k)
        if a not in cache:
            cache[a] = _model(pr, X, ok, tk, cfg, a, s7)
        mod, lab, n_tr, s2 = cache[a]
        assert ok[te].all(), "в тесте есть строки с неполными окнами"
        lnf = fit.predict(mod, X[te], lab[te])
        rows.append(pd.DataFrame({"date": pr.loc[te, "date"].to_numpy(), "ticker": tk[te], "step": y, "tp": pr.loc[te, "tp"].to_numpy(), "y": pr.loc[te, "y"].to_numpy(),
                                  "lnf": lnf + s2 / 2 if sp.sig else lnf, "n_train": n_tr, "s2": s2}))
    return pd.concat(rows, ignore_index=True)


def series_of(sp: HSpec, scope: str, p: pd.DataFrame | None = None, control: bool = False) -> pd.DataFrame:
    """Кадр (date, ticker, rv, f, tp), шаги ≤ 2025."""
    fr = forecast(panel(scope) if p is None else p, sp, scope, control)
    return frame(fr[fr["date"].dt.year <= LAST_YEAR].reset_index(drop=True))


def anchors_in(k: int, years) -> list:
    """Якоря (годы переобучения), использованные при прогнозе лет `years` (без прогрева 2016)."""
    return sorted({C5.anchor(y, k) for y in years})
