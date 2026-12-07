"""Круг 9 (лист К9-Л1): общий движок опоры «регрессия K14 по графику якорей» — части (`st25_k14`: design, defect_pairs, ols, filter_stats, predict, to_f) вызываются, не копируются.

Якорь D — дата, на которую оценена регрессия строки; строка с датой t получает прогноз регрессии своего якоря D(t). Графики:
- `k` (круг 8): D = 01.01.y, обучение по правилам `st25_k14.train_mask` (дата пары ≤ 31.12.(y−2)) и `early_mask` — движок с этими правилами обязан дать ряд p1 побитно (тест);
- `g`: D = 01.01.y, обучение — пары с целью, закрытой до D (tp < D), окно 62 месяца назад от D по ДАТЕ ПАРЫ (так же, как `st25_k14.window_start` считает окно от своей границы: месяцы через DateOffset);
- `m`: D = 1-е число месяца строки, остальное как у g.
Порог 100 пар (`st25_k14.N_MIN`), иначе строка без опоры (`net`; раннего старта у g и m нет). Фильтр и замены — как у K14 (`_fit_year`, `predict`).
Прогноз строк якоря считается блоками по (бумага, календарный месяц): матричное умножение BLAS при разном числе строк округляет по-разному (последний знак), а g и m обязаны совпасть побитно в январе; у графика k (сверка с p1) — одним блоком, как у `st25_k14`.
Имена `anchor_g`, `anchor_m`, `window_mask`, `pit_check_win` вызываются через модуль (тесты подменяют их мутантами)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import st25_k14 as K


def anchor_g(dates: np.ndarray) -> np.ndarray:
    """01.01.y даты строки."""
    return pd.to_datetime(dates).to_period("Y").to_timestamp().to_numpy("datetime64[ns]")


def anchor_m(dates: np.ndarray) -> np.ndarray:
    """1-е число месяца даты строки."""
    return pd.to_datetime(dates).to_period("M").to_timestamp().to_numpy("datetime64[ns]")


def window_mask(date, tp, base: np.ndarray, d: pd.Timestamp) -> np.ndarray:
    """Обучение якоря D: цель закрыта до D (tp < D), дата пары не раньше D − 62 месяца."""
    lo = d - pd.DateOffset(months=K.WIN_MONTHS)
    return base & (tp < np.datetime64(d)) & (date >= np.datetime64(lo))


def pit_check_win(date, tp, tr: np.ndarray, d: pd.Timestamp) -> None:
    """Независимая проверка (арифметика месяцев): цель закрыта до D, дата пары не раньше D − 62 мес. и раньше D."""
    if not len(tr):
        return
    k = d.year * 12 + d.month - 1 - K.WIN_MONTHS
    lo = pd.Timestamp(k // 12, k % 12 + 1, 1)
    tmax, dmax, dmin = pd.Timestamp(tp[tr].max()), pd.Timestamp(date[tr].max()), pd.Timestamp(date[tr].min())
    if tmax >= d or dmax >= d or dmin < lo:
        raise K.PitError(f"якорь {d.date()}: обучение {dmin.date()}…{dmax.date()}, цель до {tmax.date()} вне границ")


def rules_k() -> list:
    """Правила круга 8 (k14 и ранний старт) — для сверки движка с рядом p1."""
    return [("k14", K.train_mask), ("rannij", K.early_mask)]


def rules_win(name: str) -> list:
    return [(name, window_mask)]


def _chunks(te: np.ndarray, mon) -> list:
    """Строки прогноза якоря блоками по календарным месяцам (mon — месяц каждой строки панели; None — одним блоком, как `st25_k14.forecast`)."""
    if mon is None:
        return [te]
    return [te[mon[te] == m] for m in np.unique(mon[te])]


def forecast(p: pd.DataFrame, h: int, anchor_fn, rules: list, extra: np.ndarray | None = None, check=None, by_month: bool = True) -> tuple:
    """Опора на ВСЕ строки панели (отсортирована по бумаге и дате) по графику якорей `anchor_fn` и правилам обучения `rules` [(имя, маска(date, tp, base, D))].
    Первое правило, давшее ≥ 100 пар и полный ранг, выигрывает; иначе `net`. Столбцы и сведения {(якорь, бумага): {pravilo, n, coef}} — как у `st25_k14.forecast`; `yakor` — год строки."""
    X, ok = K.design(p)
    if extra is not None:
        X = np.hstack([X, np.asarray(extra, dtype=float)])
    clip_idx = None if extra is None else X.shape[1] - 1
    raw = p[f"y{h}"].to_numpy(dtype=float)
    yt = K.power(np.clip(np.where(np.isfinite(raw), raw, 1.0), 0.0, None))
    date, tp, tk = p["date"].to_numpy(), p[f"tp{h}"].to_numpy(), p["ticker"].to_numpy()
    base = ok & np.isfinite(raw) & np.isfinite(yt) & ~pd.isna(tp) & ~K.defect_pairs(p, h)
    anc = anchor_fn(date)
    mon = None if by_month is False else pd.to_datetime(date).to_period("M").to_numpy()
    f, repl, npar = np.full(len(p), np.nan), np.zeros(len(p), bool), np.zeros(len(p), int)
    rule, info = np.full(len(p), "net", dtype=object), {}
    groups = list(p.groupby("ticker", sort=False).indices.items())
    for a in np.unique(anc):
        d = pd.Timestamp(a)
        masks = [(n, m(date, tp, base, d)) for n, m in rules]
        for t, ix in groups:
            te = ix[(anc[ix] == a) & ok[ix]]
            if not len(te):
                continue
            for name, m in masks:
                tr = ix[m[ix]]
                fit = K._fit_year(X, yt, tr, ix, clip_idx)
                if fit is not None:
                    (check or (lambda *a_: None))(date, tp, tr, d, name)
                    break
            else:
                continue
            for part in _chunks(te, mon):
                z, bad = K.predict(X, fit[0], part, fit[1], fit[2])
                f[part], repl[part] = K.to_f(z), bad
            rule[te], npar[te] = name, len(tr)
            info[(d, t)] = {"pravilo": name, "n": len(tr), "coef": fit[0].tolist()}
    with np.errstate(all="ignore"):
        opora = np.log(f)
    yr = p["date"].dt.year.to_numpy()
    fr = pd.DataFrame({"ticker": tk, "date": p["date"].to_numpy(), "h": np.int64(h), "f": f, "opora": opora, "repl": repl, "yakor": yr.astype(np.int64),
                       "pravilo": rule.astype(str), "n_par": npar.astype(np.int64)})
    return fr, info


def build_k(p: pd.DataFrame, h: int, extra=None) -> tuple:
    """Движок на графике k (для сверки с `st25_k14.forecast`): правила k14 и ранний старт, сторож `st25_k14.pit_check`."""
    return forecast(p, h, anchor_g, rules_k(), extra, check=lambda date, tp, tr, d, name: K.pit_check(date, tp, tr, d, name), by_month=False)


def build(p: pd.DataFrame, variant: str, h: int) -> tuple:
    """Ряд опоры варианта g | m."""
    if variant not in ("g", "m"):
        raise ValueError(f"вариант {variant!r}: g | m")
    return forecast(p, h, anchor_g if variant == "g" else anchor_m, rules_win(variant), None, check=lambda date, tp, tr, d, name: pit_check_win(date, tp, tr, d))
