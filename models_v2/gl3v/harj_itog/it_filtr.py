"""HARJ-ITOG: результат без фильтра больших прогнозов рядом с результатом с фильтром (пункт 4). ŷ — прогноз в корневой шкале до фильтра; границы фильтра lo, hi — min и max цели обучения бумаги и якоря.
Варианты: «с» — ряд движка; «А» — F = ŷ², где ŷ ≤ 0 или не конечен — замена средним, как в фильтре; «Б» — F = ŷ² без каких-либо замен (пол 1e-10 только для ŷ = 0; не конечный ŷ — замена, число показано).
Движок не правится: функции `filt` и `_fit_ticker` оборачиваются записью аргументов; ряд пересчитывается тем же кодом."""
from __future__ import annotations

from unittest import mock

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq
from models_v2.gl3v.harj_k3 import k3_dvizhok as D, k3_spec as S3

from . import it_metr as M, it_spec as S

CATS = ("в границах", "выше максимума", "ниже минимума (ŷ > 0)", "ŷ ≤ 0", "не конечен")


def category(d: pd.DataFrame) -> np.ndarray:
    y, lo, hi = d["yhat"].to_numpy(), d["lo"].to_numpy(), d["hi"].to_numpy()
    with np.errstate(invalid="ignore"):
        return np.select([~np.isfinite(y), y <= 0, y < lo, y > hi], [CATS[4], CATS[3], CATS[2], CATS[1]], CATS[0])


def raw_forecast(p: pd.DataFrame, st, h: int, scope: str) -> pd.DataFrame:
    """Кадр движка (date, ticker, rv, f, tp, repl, step, n_train) + yhat, lo, hi, mean (в шкале формы, до фильтра) и cat — причина замены."""
    seen, parts = {}, []
    orig_filt, orig_fit = D.filt, D._fit_ticker  # noqa: SLF001
    dates = p["date"].to_numpy()

    def filt(z, lo, hi, mean):
        seen.update(z=np.array(z, dtype=float), lo=lo, hi=hi, mean=mean)
        return orig_filt(z, lo, hi, mean)

    def fit(X, yt, tr, te, tk, t, form, a, st_):
        j, z, repl, meta = orig_fit(X, yt, tr, te, tk, t, form, a, st_)
        parts.append(pd.DataFrame({"ticker": tk[j], "date": dates[j], "yhat": seen["z"], "lo": seen["lo"], "hi": seen["hi"], "mean": seen["mean"]}))
        return j, z, repl, meta

    with mock.patch.object(D, "filt", filt), mock.patch.object(D, "_fit_ticker", fit):
        fr, _ = D.forecast(p, st, h, scope)
    out = fr.merge(pd.concat(parts, ignore_index=True), on=["ticker", "date"], how="left", validate="one_to_one")
    cat = category(out)
    assert ((cat != CATS[0]) == out["repl"].to_numpy()).all(), "признак замены не совпал с границами фильтра"
    return out.assign(cat=cat)


def variants(d: pd.DataFrame) -> dict:
    """Кадры (date, ticker, rv, tp, f) трёх вариантов: 'с' — фильтр; 'А' — без замен там, где ŷ > 0 (ŷ ≤ 0 и не конечный — среднее); 'Б' — F = ŷ² без замен (кроме не конечного)."""
    y, base = d["yhat"].to_numpy(), d["f"].to_numpy()
    sq = np.clip(np.where(np.isfinite(y), y, 0.0) ** 2, S3.EPS, None)
    cols = ["date", "ticker", "rv", "tp"]
    return {"с": d[cols + ["f"]].copy(), "А": d[cols].assign(f=np.where(np.isfinite(y) & (y > 0), sq, base)), "Б": d[cols].assign(f=np.where(np.isfinite(y), sq, base))}


def counts(d: pd.DataFrame) -> pd.DataFrame:
    """Замены по году даты прогноза и причине (full: годы 2017–2025)."""
    y = pd.to_datetime(d["date"]).dt.year
    t = pd.crosstab(y, d["cat"]).reindex(columns=list(CATS), fill_value=0).reindex(list(S.YEARS), fill_value=0)
    t["замен"] = t[list(CATS[1:])].sum(axis=1)
    return t


def worst_rows(d: pd.DataFrame, variant: str, n: int = 10) -> pd.DataFrame:
    """Топ-n строк варианта по QLIKE (бумага, дата прогноза, ŷ, RV, F, QLIKE; рядом QLIKE той же строки с фильтром); даты цели не выводятся."""
    v = variants(d)[variant]
    pos = (v["rv"] > 0).to_numpy()
    q = np.where(pos, evalq.qlike(np.where(pos, v["rv"], 1.0), v["f"]), np.nan)
    qf = np.where(pos, evalq.qlike(np.where(pos, d["rv"], 1.0), d["f"]), np.nan)
    out = pd.DataFrame({"вариант": variant, "бумага": d["ticker"], "дата": pd.to_datetime(d["date"]).dt.date, "ŷ": d["yhat"], "RV": d["rv"], "F": v["f"], "QLIKE": q, "QLIKE_с_фильтром": qf, "причина": d["cat"]})
    return out.sort_values("QLIKE", ascending=False).head(n).reset_index(drop=True)


def m17s(d: pd.DataFrame, window: str) -> dict:
    return {k: M.m17_of(v, window) for k, v in variants(d).items()}
