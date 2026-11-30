"""T1 цикл 12: счёт рядов A1 и A2 (HAR-J h = 22 с собственным прогнозом h = 5). Цикл шагов — как `t1c10.c10_eng.forecast22` (`diss`, расширяющееся окно, годовое переобучение, свободный член бумаги).

Внутри каждого шага Y: (1) модель HAR-J h = 5 (регрессоры d, w, m, ln J_t, `Cjfe`) обучается по тем же закрытым парам шага (строки обучения h = 22, цель — RV дня t + 5) и даёт ln ŷ5 для строк обучения и теста (признаки дня d);
(2) модель h = 22: A1 — столбцы J1b (d, w, m, доля скачка за месяц) плюс ln ŷ5; A2 — только ln ŷ5. Прогноз h = 5 — функция признаков дня d и закрытых пар шага: будущего и пар после границы обучения в нём нет.
Столбец, нулевой на всей обучающей выборке, исключается (как в `c10_eng.kept`): при ln ŷ5 ≡ 0 вариант A1 равен J1b побитно. Функции принимают панель (тесты — на синтетике)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t1 import engine, fit
from models_v2.gl3v.t1c10 import c10_eng as E10, c10_feat as F10, c10_spec as S10
from models_v2.gl3v.t1s import s_calc
from models_v2.gl3v.t1s3 import s3_calc as C3

from . import spec as S

frame = s_calc.frame


def h5_feature(pr5: pd.DataFrame, X5: np.ndarray, ok5: np.ndarray, tk: np.ndarray, tr: np.ndarray, te: np.ndarray) -> tuple:
    """(ln ŷ5 строк обучения, ln ŷ5 строк теста, мета). Обучение h = 5 — строки `tr` шага (закрытые пары), цель ln(RV дня t + 5)."""
    tr5 = tr[np.isin(tr, pr5.index.to_numpy())]
    tr5 = tr5[ok5[tr5]]
    mod = fit.fit(X5[tr5], np.log(pr5.loc[tr5, "y"].to_numpy() + 1e-10), tk[tr5], "fe", None)
    g_tr = fit.predict(mod, X5[tr], tk[tr])
    g_te = fit.predict(mod, X5[te], tk[te])
    return g_tr, g_te, {"n_train5": len(tr5), "slopes5": [float(v) for v in next(iter(mod["t"].values()))[0]]}


def compose(variant: str, X0_rows: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Матрица модели h = 22: A1 — столбцы J1b и ln ŷ5; A2 — один столбец ln ŷ5."""
    if variant == "A1":
        return np.column_stack([X0_rows, g])
    if variant == "A2":
        return g[:, None]
    raise ValueError(f"вариант {variant!r}")


def forecast(p: pd.DataFrame, variant: str, scope: str, zero_g5: bool = False) -> pd.DataFrame:
    """Прогнозы ln ŷ22 шагов 2016…: столбцы date, ticker, step, tp, y, lnf, n_train. zero_g5 — только тест вложения (ln ŷ5 ≡ 0)."""
    cfg = F10.CFG
    X0, ok = F10.build22(p, "J1b")
    X5, ok5 = C3.x_of(p, S.REGS5)
    pr, pr5, tk, rows, coefs = data.pairs(p, S.H22), data.pairs(p, S.H5), p["ticker"].to_numpy(), [], []
    for y in [2016] + list(wf.STEPS[scope]):
        st = wf.split(pr, y, 0, cfg["rule"], cfg["freq"], cfg["window"], 0)
        te = st.test
        if not len(te):
            continue
        tr, _ = engine._train_idx(cfg, st, pr, None, y)
        tr = tr[ok[tr]]
        assert ok[te].all() and ok5[te].all() and ok5[tr].all(), "в тесте или обучении есть строки с неполными окнами"
        assert pr.loc[tr, "tp"].max() < pr.loc[te, "date"].min(), "пара обучения закрыта после начала теста (эмбарго h)"
        g_tr, g_te, m5 = h5_feature(pr5, X5, ok5, tk, tr, te)
        if zero_g5:
            g_tr, g_te = np.zeros(len(tr)), np.zeros(len(te))
        Xt, Xe = compose(variant, X0[tr], g_tr), compose(variant, X0[te], g_te)
        k = E10.kept(Xt)
        mod = fit.fit(Xt[:, k], np.log(pr.loc[tr, "y"].to_numpy() + 1e-10), tk[tr], cfg["het"], None)
        b = np.zeros(Xt.shape[1])
        b[k] = next(iter(mod["t"].values()))[0]
        coefs.append({"step": y, "n_train": len(tr)} | {f"b{i}": float(v) for i, v in enumerate(b)} | {"n_train5": m5["n_train5"]})
        rows.append(pd.DataFrame({"date": pr.loc[te, "date"].to_numpy(), "ticker": tk[te], "step": y, "tp": pr.loc[te, "tp"].to_numpy(), "y": pr.loc[te, "y"].to_numpy(),
                                  "lnf": fit.predict(mod, Xe[:, k], tk[te]), "n_train": len(tr)}))
    out = pd.concat(rows, ignore_index=True)
    out.attrs["coef"] = coefs
    return out


def series(p: pd.DataFrame, variant: str, scope: str, zero_g5: bool = False) -> pd.DataFrame:
    """Кадр (date, ticker, rv, f, tp) варианта h = 22, КЛ0, шаги ≤ LAST_YEAR; наклоны по шагам — в attrs['coef']."""
    fr = forecast(p, variant, scope, zero_g5)
    out = frame(fr[fr["date"].dt.year <= S10.LAST_YEAR].reset_index(drop=True))
    out.attrs["coef"] = fr.attrs["coef"]
    return out


def j1b(p: pd.DataFrame, scope: str) -> pd.DataFrame:
    """База: J1b движка цикла 10 (КЛ0) — ряд `T1c10.J1b.KL0`."""
    return E10.series22(p, "J1b", scope)


def assert_dev(frame_: pd.DataFrame) -> None:
    """Выбор калибровки и решения — только на dev: кадр с t⁺ > 31.12.2021 — отказ (КЛ по full запрещена)."""
    if pd.to_datetime(frame_["tp"]).max() > S.DEV_END:
        raise ValueError("выбор — только на dev (t⁺ ≤ 31.12.2021)")
