"""UPR8: движок HAR-J h1, h5, h22 для ступеней упрощения. Цикл шагов — `t1s7.calc` (`diss`, расширяющееся окно, МНК sklearn, ln(y + 1e-10), якоря `t1s5.calc.anchor`);
блок RV: dwm (d, w, m раздельно), d_wm (d и w + m), sum (d + w + m), w_m (w, m), wm (w + m); скачок: ln J_t (h = 1, 5) или доля скачка за 22 сессии (h = 22, `t1c10.J1b`).
Скачок остаётся в каждой версии (Ж-323: «не подменять HAR-J моделью HAR-RV»): `jump = False` допустим только как контроль (`control = True`), иначе отказ до расчёта.
Свободные члены: pool (общий), fe (бумаги), grp (ng групповых, состав — по обучающим парам якоря). Базы совпадают побитно с рядами `T1s5.Z.K1E1`, `T1S7.h5.Z.E2P6`, `T1c10.J1b` (тесты).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t1 import engine, fit
from models_v2.gl3v.t1c10 import c10_feat as F10
from models_v2.gl3v.t1s3 import s3_calc as C3
from models_v2.gl3v.t1s5 import calc as C5
from models_v2.gl3v.t1s7 import calc as C7, spec as S7

LAST_YEAR = 2025
RVS = ("dwm", "d_wm", "sum", "w_m", "wm")
panel, frame = C3.panel, C3.frame


class JumpRefused(Exception):
    """Версия HAR-J без компоненты скачков не может быть кандидатом (Ж-323)."""


@dataclass(frozen=True)
class HSpec:
    h: int
    rv: str = "dwm"
    het: str = "fe"
    ng: int = 0
    sig: bool = False  # K1: прибавка σ̂²/2 к ln-прогнозу внутри модели
    jt: str = "lnJ"  # lnJ — ln J_t; share22 — доля скачка за 22 сессии
    jump: bool = True
    k: int = 1  # шаг переобучения, лет


def need_jump(sp: HSpec, control: bool = False) -> None:
    if not sp.jump and not control:
        raise JumpRefused("HAR-J без скачков допустим только как контроль (Ж-323)")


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
    raise ValueError(f"rv {rv!r}")


def x_of(p: pd.DataFrame, sp: HSpec) -> tuple:
    """(X, ok, имена столбцов): блок RV + столбец скачка (последний). Маска ok — как у базы клетки (полные окна d, w, m; h = 22 — `feat.build` FINAL)."""
    if sp.jt == "share22":
        X0, ok = F10.build22(p, "J1b")  # d, w, m, доля скачка
        d, w, m, jt = X0[:, 0], X0[:, 1], X0[:, 2], X0[:, 3]
    else:
        X, ok = C3.x_of(p, ("d", "w", "m", "J0"))
        d, w, m, jt = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    B = combine(d, w, m, sp.rv)
    names = {"dwm": ["d", "w", "m"], "d_wm": ["d", "w+m"], "sum": ["d+w+m"], "w_m": ["w", "m"], "wm": ["w+m"]}[sp.rv]
    if sp.jump:
        B, names = np.column_stack([B, jt]), names + ["J"]
    return B, ok, names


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
            cache[a] = C7._model(pr, X, ok, tk, cfg, a, s7)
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
