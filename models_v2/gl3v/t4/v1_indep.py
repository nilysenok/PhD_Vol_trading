"""R-b: повторная реализация правила V1 по тому же описанию (карточка C0 п. 2.1), без использования `v1_rule`.

Отличия формы: сетка — целые k/100; QLIKE — построчно через список; соединение рядов — merge по ключам;
перебор — явный цикл с хранением всех значений и выбором первого строгого минимума. Автор тот же, что у R-a,
поэтому это проверка кода, а не независимого толкования (см. отчёт).
Только вариант R: сохранённые прогнозы, без очистки, шаг 2017 — по тестовым прогнозам, как опубликовано.
"""
from __future__ import annotations

import math

import pandas as pd


def _q(y, f):
    s, n = 0.0, 0
    for a, b in zip(y, f):
        if a > 1e-12 and math.isfinite(a) and math.isfinite(b):
            r = a / max(b, 1e-10)
            s += r - math.log(r) - 1.0
            n += 1
    return s / n


def _join(frames):
    m = None
    for k, d in frames.items():
        x = d[["date", "ticker", "rv_actual", "rv_pred"]].rename(columns={"rv_pred": k})
        if m is None:
            m = x.rename(columns={"rv_actual": "y"})
        else:
            m = m.merge(x.drop(columns="rv_actual"), on=["date", "ticker"], how="inner")
    return m.reset_index(drop=True)


def _fit(v):
    y = list(v["y"])
    qx, ql = _q(y, list(v["xgboost"])), _q(y, list(v["lightgbm"]))
    name = "xgboost" if qx < ql else "lightgbm"
    ml, har = list(v[name]), list(v["har"])
    scores = []
    for k in range(61):
        w = k / 100.0
        scores.append(_q(y, [max(w * a + (1 - w) * b, 1e-10) for a, b in zip(har, ml)]))
    best_k, best = 0, _q(y, ml)  # старт: w = 0 при QLIKE самого ML
    for k, s in enumerate(scores):
        if s < best:
            best, best_k = s, k
    w = best_k / 100.0
    if best_k == 0:
        a, b = 1.0 / (_q(y, har) + 1e-10), 1.0 / (_q(y, ml) + 1e-10)
        w = a / (a + b)
    return name, min(max(w, 0.05), 0.55)


def run(har, xgb, lgb, years):
    """Прогнозы V1 (date, ticker, rv, f) по годам `years`; аргументы — сохранённые ряды одного горизонта."""
    fr = {"har": har, "xgboost": xgb, "lightgbm": lgb}
    out = []
    for Y in years:
        yr = {k: d[d["year"] == Y] for k, d in fr.items()}
        t = _join(yr)
        prev = {k: d[d["year"] == Y - 1] for k, d in fr.items()}
        if all(len(d) for d in prev.values()):
            name, w = _fit(_join(prev))
        else:
            ty = list(t["y"])
            name = "xgboost" if _q(ty, list(t["xgboost"])) < _q(ty, list(t["lightgbm"])) else "lightgbm"
            w = 0.20
        f = [max(w * a + (1 - w) * b, 1e-10) for a, b in zip(t["har"], t[name])]
        out.append(pd.DataFrame({"date": t["date"], "ticker": t["ticker"], "rv": t["y"], "f": f}))
    return pd.concat(out, ignore_index=True)
