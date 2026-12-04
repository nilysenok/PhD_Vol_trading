"""HARJ-ITOG: тест 2019 по определению диссертации — ОТДЕЛЬНЫЙ прогон спецификации (гипотеза и протокол — `docs/plany/harj/ITOG/TEST2019_DO_SCHETA.md`, записаны до счёта).
Оценка по каждому тикеру на парах с датой 2014–2017 и закрытой целью (дата цели ≤ 31.12.2017), без дефектных пар; 2018 в оценку не входит (прогноз 2018 — валидационный, той же оценкой);
тест — прогнозы с датой 2019, одна оценка на весь год; фильтр — по цели обучения этого прогона. Строительные блоки движка (`harj_k3.k3_dvizhok`) только импортируются."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_k3 import k3_dvizhok as D

from . import it_spec as S


class SplitError(Exception):
    """Обучающая выборка отдельного прогона нарушает границы: дата вне 2014–2017 или цель позже 31.12.2017."""


def train_mask(date, tp, base: np.ndarray) -> np.ndarray:
    """Строки обучения: дата в [01.01.2014, 31.12.2017], дата цели ≤ 31.12.2017 (из допустимых `base`: окна и цель конечны, пара не дефектная)."""
    return base & (date >= np.datetime64(pd.Timestamp(S.TRAIN_START))) & (date <= np.datetime64(pd.Timestamp(S.TRAIN_END))) & (tp <= np.datetime64(pd.Timestamp(S.TRAIN_END)))


def split_check(date, tp, m: np.ndarray) -> dict:
    """Независимая от маски проверка (границы — литералы из `it_spec`): иначе SplitError. Возвращает границы обучения."""
    if not m.any():
        raise SplitError("пустое обучение")
    d0, d1, t1 = pd.Timestamp(date[m].min()), pd.Timestamp(date[m].max()), pd.Timestamp(tp[m].max())
    if d0 < pd.Timestamp(S.TRAIN_START) or d1 > pd.Timestamp(S.TRAIN_END) or t1 > pd.Timestamp(S.TRAIN_END):
        raise SplitError(f"обучение вне границ: даты {d0.date()}…{d1.date()}, цель до {t1.date()}")
    return {"min_date": str(d0.date()), "max_date": str(d1.date()), "max_tp": str(t1.date())}


def _inputs(p: pd.DataFrame, st, h: int) -> tuple:
    X, ok = D.design(p, st)
    raw = p[f"yc{h}" if st.mean else f"y{h}"].to_numpy(dtype=float)
    yt = D.target_form(np.where(np.isfinite(raw), raw, 1.0), st.form)
    date, tp, tk = p["date"].to_numpy(), p[f"tp{h}"].to_numpy(), p["ticker"].to_numpy()
    base = ok & np.isfinite(raw) & np.isfinite(yt) & ~pd.isna(tp) & ~D.defect_flags(p, D.scan_days(p), st, h)
    return X, ok, yt, date, tp, tk, base


def run(p: pd.DataFrame, st, h: int, mask_fn=None, tickers=None) -> tuple:
    """(кадр прогнозов 2018 и 2019 той же оценкой: date, ticker, rv, f, tp, repl, step, n_train; сведения). `mask_fn(date, tp, base)` — только для мутантов теста."""
    X, ok, yt, date, tp, tk, base = _inputs(p, st, h)
    m = (mask_fn or train_mask)(date, tp, base)
    lim = split_check(date, tp, m)
    tr = np.flatnonzero(m)
    yr = p["date"].dt.year.to_numpy()
    te = np.flatnonzero(np.isin(yr, (S.VAL_YEAR, S.TEST_YEAR)) & np.isfinite(p[f"y{h}"].to_numpy(dtype=float)))
    assert ok[te].all(), "в тесте есть строки с неполными окнами"
    rows, info = [], {"_train": lim}
    for t in tickers or S.TICKERS:
        j, z, repl, meta = D._fit_ticker(X, yt, tr, te, tk, t, st.form, S.TEST_YEAR, st)  # noqa: SLF001
        info[t] = meta
        rows.append(pd.DataFrame({"date": date[j], "ticker": tk[j], "rv": p[f"y{h}"].to_numpy()[j], "f": D.to_f(z, st.form), "tp": tp[j], "repl": repl, "step": yr[j], "n_train": meta["n"]}))
    fr = pd.concat(rows, ignore_index=True).sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
    return fr, info


def slice_of_common(common_full: pd.DataFrame) -> pd.DataFrame:
    """Строки 2019 общего ряда full (справочно; НЕ тест по определению)."""
    return common_full[pd.to_datetime(common_full["date"]).dt.year == S.TEST_YEAR].reset_index(drop=True)


def train_difference(p: pd.DataFrame, st, h: int) -> pd.DataFrame:
    """Разность обучающих выборок общего ряда (якорь 2019, правило `diss`) и отдельного прогона, по бумагам: пар в общем, в отдельном, только в общем из-за цели в 2018 и из-за даты до 2014."""
    _, _, _, date, tp, tk, base = _inputs(p, st, h)
    com, sep = D.train_mask(st, S.TEST_YEAR, date, tp, base), train_mask(date, tp, base)
    only = com & ~sep
    late = only & (tp > np.datetime64(pd.Timestamp(S.TRAIN_END)))
    early = only & (date < np.datetime64(pd.Timestamp(S.TRAIN_START)))
    rows = [{"ticker": t, "общий": int((com & (tk == t)).sum()), "отдельный": int((sep & (tk == t)).sum()), "только_в_общем_цель_2018": int((late & (tk == t)).sum()),
             "только_в_общем_дата_до_2014": int((early & (tk == t)).sum()), "отдельный_не_входит_в_общий": int((sep & ~com & (tk == t)).sum())} for t in S.TICKERS]
    return pd.DataFrame(rows)
