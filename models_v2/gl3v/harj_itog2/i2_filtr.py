"""HARJ-ITOG2: фильтр больших прогнозов — результат без фильтра рядом с результатом с фильтром (правило — `docs/plany/harj/FILTR/PRAVILO_FILTRA.md`, «как в карточке»). ŷ — прогноз в шкале формы (степень λ) до фильтра,
lo/hi/mean — min, max и среднее цели обучения бумаги и якоря. Варианты (ряд — кадр движка с `yhat, lo, hi, mean, cat, repl, f`; F = ŷ^(1/λ), как `to_f` движка, пол 1e-10):
«с» — фильтр (ряд проекта); «А» — без замен там, где ŷ > 0 (ŷ ≤ 0 и не конечный — замена средним, как в фильтре); «Б» — F = ŷ^(1/λ) без замен вообще (ŷ ≤ 0 — пол 1e-10, потеря огромна; не конечный — замена);
«О» — обрезка до границы: ŷ вне [lo, hi] → ближайшая граница (ŷ ≤ 0 → lo), не конечный → среднее; «П» — предыдущий прогноз: замена → последний НЕ заменённый прогноз той же бумаги (раньше по дате; нет такого → значение фильтра).
«О» и «П» в образце `harj_itog` не считались — добавлены по заданию, правила записаны здесь."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_itog import it_filtr as IF
from models_v2.gl3v.harj_pod import pd_dvizhok as E

from . import i2_metr as M, i2_spec as S

CATS = IF.CATS
NAMES = ("с", "А", "Б", "О", "П")
WINDOWS = ("dev", "full", "тест 2019")


def variants(d: pd.DataFrame, lam: float) -> dict:
    """Кадры (date, ticker, rv, tp, f) вариантов 'с', 'А', 'Б', 'О', 'П' (определения — в шапке модуля)."""
    y, base, bad = d["yhat"].to_numpy(), d["f"].to_numpy(), d["repl"].to_numpy()
    sq = E.to_f(np.where(np.isfinite(y), y, 0.0), lam)
    cut = E.to_f(np.where(np.isfinite(y), np.clip(y, d["lo"].to_numpy(), d["hi"].to_numpy()), d["mean"].to_numpy()), lam)
    good = pd.Series(np.where(bad, np.nan, base)).groupby(d["ticker"].to_numpy()).ffill().to_numpy()
    cols = ["date", "ticker", "rv", "tp"]
    return {"с": d[cols + ["f"]].copy(), "А": d[cols].assign(f=np.where(np.isfinite(y) & (y > 0), sq, base)), "Б": d[cols].assign(f=np.where(np.isfinite(y), sq, base)),
            "О": d[cols].assign(f=np.where(bad, cut, base)), "П": d[cols].assign(f=np.where(bad & np.isfinite(good), good, base))}


def window_rows(d: pd.DataFrame, window: str) -> pd.DataFrame:
    """Строки окна: dev и full — весь кадр; «тест 2019» — только прогнозы 2019 года (2018 — валидация)."""
    return d[pd.to_datetime(d["date"]).dt.year == S.TEST_YEAR] if window == "тест 2019" else d


def m17s(d: pd.DataFrame, lam: float, window: str) -> dict:
    """М17 окна для пяти вариантов: dev/full — окно проекта, тест 2019 — год 2019 прогона."""
    kw = {"years": [S.TEST_YEAR]} if window == "тест 2019" else {"window": window}
    return {k: M.m17(v, **kw) for k, v in variants(d, lam).items()}


def counts(d: pd.DataFrame) -> dict:
    return {"замен": int(d["repl"].sum()), "выше максимума": int((d["cat"] == CATS[1]).sum()), "ниже минимума (ŷ > 0)": int((d["cat"] == CATS[2]).sum()),
            "ŷ ≤ 0": int((d["cat"] == CATS[3]).sum()), "не конечен": int((d["cat"] == CATS[4]).sum())}


def m17_table(Z: dict, lam: float) -> pd.DataFrame:
    """Строки (h, окно): М17 пяти вариантов и число замен по причинам."""
    rows = []
    for h in S.HORIZONS:
        for w in WINDOWS:
            d = Z[("test" if w == "тест 2019" else w, h)]
            rows.append({"h": h, "окно": w, **{f"М17_{k}": v for k, v in m17s(d, lam, w).items()}, **counts(window_rows(d, w))})
    return pd.DataFrame(rows)


def zameny_table(Z: dict) -> pd.DataFrame:
    """Замены по годам и бумагам (только строки с заменой): окно, h, бумага, год даты прогноза, число и причины."""
    rows = []
    for w in WINDOWS:
        for h in S.HORIZONS:
            d = Z[("test" if w == "тест 2019" else w, h)]
            d = d[d["repl"]].assign(год=lambda x: pd.to_datetime(x["date"]).dt.year)
            for (t, y), g in d.groupby(["ticker", "год"]):
                rows.append({"окно": w if w != "тест 2019" else f"тест 2019 (прогон, год {y})", "h": h, "бумага": t, "год": int(y), **counts(g)})
    return pd.DataFrame(rows, columns=["окно", "h", "бумага", "год", "замен", *CATS[1:]])


def goda_table(Z: dict, lam: float) -> pd.DataFrame:
    """По годам full 2017–2025: замен и М17 года (по бумагам) пяти вариантов; пул строк года (таблица 3.2) — «с» и «А»."""
    rows = []
    for h in S.HORIZONS:
        d = Z[("full", h)]
        vs = {k: M.year_rows(v, h) for k, v in variants(d, lam).items()}
        yr = pd.to_datetime(d["date"]).dt.year
        for i, y in enumerate(S.YEARS):
            rows.append({"h": h, "год": y, "замен": int(d["repl"][yr == y].sum()), **{f"М17_года_{k}": vs[k]["по_бумагам_М17_года"].iloc[i] for k in NAMES},
                         **{f"пул_года_{k}": vs[k]["по_годам_пул_года"].iloc[i] for k in ("с", "А")}})
    return pd.DataFrame(rows)
