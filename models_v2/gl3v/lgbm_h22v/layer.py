"""Карточка H22-53: слой уровня над финальным рядом (ENS.K) по премии RVI. Без обучения бустинга; PIT.

Остаток строки r_i = ln RV_i − ln F_i; закрытые на дате прогноза d строки — с датой цели t⁺ ≤ d. Закрытых меньше `MIN_ROWS` — поправка 0.
Иначе по закрытым строкам пул-МНК r на p (премия на дате прогноза строки): b = cov(p, r) / var(p); поправка c(d) = λ·b·(p(d) − p̄), λ = ½, F′ = F·exp(c). Пропуск p — поправка 0.
Накопленные суммы по строкам, отсортированным по t⁺: строка видит только строки с t⁺ ≤ её даты. После регистрации карточек файл не правится.
"""
from __future__ import annotations

import numpy as np

LAM, MIN_ROWS = 0.5, 17 * 60


def level_layer(date, tp, rv, f, p, lam: float = LAM, min_rows: int = MIN_ROWS) -> tuple:
    """(F′, c): ряд после слоя и поправка (ln) по строкам; массивы одной длины, date и tp — datetime64."""
    date, tp = np.asarray(date, "datetime64[ns]"), np.asarray(tp, "datetime64[ns]")
    r, p = np.log(np.asarray(rv, float)) - np.log(np.asarray(f, float)), np.asarray(p, float)
    ok = np.isfinite(r) & np.isfinite(p) & ~np.isnat(tp)
    o = np.argsort(np.where(np.isnat(tp), np.datetime64("2262-01-01"), tp), kind="stable")
    ts = tp[o]
    w = ok[o].astype(float)
    ps, rs = np.where(ok[o], p[o], 0.0), np.where(ok[o], r[o], 0.0)
    cum = {k: np.r_[0.0, np.cumsum(v)] for k, v in (("n", w), ("p", ps), ("r", rs), ("pp", ps * ps), ("pr", ps * rs))}
    k = np.searchsorted(ts, date, side="right")  # число строк с t⁺ ≤ d
    n = cum["n"][k]
    with np.errstate(invalid="ignore", divide="ignore"):
        pb, rb = cum["p"][k] / n, cum["r"][k] / n
        var, cov = cum["pp"][k] / n - pb * pb, cum["pr"][k] / n - pb * rb
        b = np.where(var > 1e-12, cov / var, 0.0)
        c = np.where((n >= min_rows) & np.isfinite(p), lam * b * (p - pb), 0.0)
    c = np.where(np.isfinite(c), c, 0.0)
    return np.asarray(f, float) * np.exp(c), c
