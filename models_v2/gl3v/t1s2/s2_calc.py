"""T1S2: расчёт рядов упрощённых HAR-J (карточка `T1/S2/S2_CARD.md`). Цикл шагов — как `t1s.s_calc.base_forecast` (`diss`, МНК sklearn, ln(y + 1e-10));
добавлены долгосрочный уровень L и переобучение раз в k лет. При k = 1 и без L прогноз совпадает с `t1s.s_calc` побитно (тест вложения)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t1 import engine, feat, fit
from models_v2.gl3v.t1s import s_calc as C1

from . import s2_spec as S

panel = C1.panel
frame, calibrate = C1.frame, C1.calibrate


def long_run(p: pd.DataFrame) -> np.ndarray:
    """Среднее RV бумаги по всем её дням ≤ t (расширяющееся, с подстановкой Д4 как у окон); при числе дней < LMIN — NaN. Будущего нет."""
    s = feat.rv_pos(p)[0]
    g = s.groupby(p["ticker"], sort=False)
    mean = g.transform(lambda x: x.expanding().mean())
    return mean.where(g.cumcount() + 1 >= S.LMIN).to_numpy()


def x_of(p: pd.DataFrame, regs: tuple) -> tuple:
    """Регрессоры (ln окон RV, кончающихся днём t; ln L) в порядке regs и маска пригодных строк."""
    d, w, m = feat.rv_block(p, "d0")
    src = {"d": d, "w": w, "m": m}
    cols = [np.asarray(src[r]) if r != "L" else long_run(p) for r in regs]
    raw = np.column_stack(cols)
    return feat.lg(raw), np.isfinite(raw).all(axis=1)


def anchor(y: int, k: int) -> int:
    """Год шага, чьей моделью прогнозируется год y: 2017, 2017 + k, …; прогрев 2016 — сам себе."""
    return y if y < S.ANCHOR0 else S.ANCHOR0 + k * ((y - S.ANCHOR0) // k)


def _model(pr, X, ok, tk, cfg, a: int):
    st = wf.split(pr, a, 0, cfg["rule"], cfg["freq"], cfg["window"], 0)
    tr, _ = engine._train_idx(cfg, st, pr, None, a)
    tr = tr[ok[tr]]
    return fit.fit(X[tr], np.log(pr.loc[tr, "y"].to_numpy() + 1e-10), tk[tr], cfg["het"], None), len(tr)


def base_forecast(p: pd.DataFrame, sp: S.Spec, h: int, scope: str) -> pd.DataFrame:
    """Прогнозы ln ŷ всех шагов. Год теста y прогнозируется моделью шага anchor(y, k), обученной по парам года < anchor − 1. Столбцы как у t1s."""
    cfg = engine.cfg_full({"timing": "d0", "jump": "none", "het": sp.het})
    X, ok = x_of(p, sp.regs)
    pr, tk, cache, rows = data.pairs(p, h), p["ticker"].to_numpy(), {}, []
    for y in [2016] + list(wf.STEPS[scope]):
        te = wf.split(pr, y, 0, cfg["rule"], cfg["freq"], cfg["window"], 0).test
        if not len(te):
            continue
        a = anchor(y, sp.k)
        if a not in cache:
            cache[a] = _model(pr, X, ok, tk, cfg, a)
        mod, n_tr = cache[a]
        assert ok[te].all(), "в тесте есть строки с неполными окнами"
        rows.append(pd.DataFrame({"date": pr.loc[te, "date"].to_numpy(), "ticker": tk[te], "step": y, "tp": pr.loc[te, "tp"].to_numpy(),
                                  "y": pr.loc[te, "y"].to_numpy(), "lnf": fit.predict(mod, X[te], tk[te]), "n_train": n_tr}))
    return pd.concat(rows, ignore_index=True)


def series_of(sp: S.Spec, h: int, scope: str) -> pd.DataFrame:
    return frame(base_forecast(panel(scope), sp, h, scope))


def select(base: pd.DataFrame, h: int, kls: tuple) -> tuple:
    """Выбор КЛ по правилу (24) на СОБСТВЕННОМ ряде кандидата (толкование (37)); ("KL0",) — калибровки нет. Возвращает (КЛ, строки, итоговый ряд)."""
    if kls == ("KL0",):
        return "KL0", [], base
    alts = {v: calibrate(base, h, v) for v in kls}
    rows, pick = C1.dev_rows(base, alts, h)
    return pick, rows, (base if pick == "KL0" else alts[pick])
