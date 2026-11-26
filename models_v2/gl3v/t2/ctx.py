"""Контекст пар (признаки на t, цели) шкалы О для одного горизонта и набора признаков; scope только dev.

Порядок строк — как у `all_data` оригинала (ранг из core.x0_order): от него зависит subsample XGBoost; одинаков у всех
конфигураций, чтобы вклад ступени не смешивался с шумом порядка. Индексы блоков — по правилу t⁺ (карточка 3.0).
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.t2 import core

END = lambda y: pd.Timestamp(int(y), 12, 31)  # noqa: E731
YEARS = core.YEARS


class Ctx:
    def __init__(self, h: int, feat: str = "mix", extra: bool = False, cols8: bool = False, scope: str = "dev"):
        self.h, self.feat, self.extra, self.cols8, self.scope = h, feat, extra, cols8, scope
        panel = data.load(scope, "diss", fill="median") if feat == "x0" else data.load(scope, "mix")
        pr = data.pairs(panel, h)
        pr = pr.merge(core.x0_order(), on=["date", "ticker"], how="left", validate="one_to_one")
        if scope == "dev":
            assert pr["rank"].notna().all()
        else:  # full: строки до 2021 — в порядке оригинала, позже — по (дата, бумага) после них
            assert pr.loc[pr["rank"].isna(), "date"].min() > core.DEV_END
        pr = pr.sort_values(["rank", "date", "ticker"], kind="stable").reset_index(drop=True)
        if scope == "dev":
            assert pr["date"].max() <= core.DEV_END and pr["tp"].max() <= core.DEV_END
        else:
            assert pr["date"].max() <= data.CUT[scope] and pr["tp"].max() <= data.CUT[scope]
        if cols8:
            cols = list(data.HARJ_D0)
            assert len(cols) == 8
        else:
            cols = data.feature_names("diss") + (["rv_w0", "rv_m0"] if extra else [])
        X = pr[cols].to_numpy(dtype=float)
        self.n_inf = int(np.isinf(X).sum())
        if feat == "x0":
            self.X = core.clean(X).astype(np.float32)
        else:  # NaN родные; ±inf (XGBoost их не принимает) → NaN, не 0 (Д4); счётчик — в отчёт
            self.X = X.astype(np.float32)
            self.X[np.isinf(self.X)] = np.nan
        self.cols = cols
        self.date, self.tp = pr["date"].to_numpy(), pr["tp"].to_numpy()
        self.year = pr["date"].dt.year.to_numpy()
        self.ticker = pr["ticker"].to_numpy()
        self.y = pr["y"].to_numpy(dtype=float)
        self.yc = pr[f"yc{h}"].to_numpy(dtype=float)
        self.m0 = pr["rv_m0"].to_numpy(dtype=float)
        self.n = len(pr)
        hh = hashlib.sha256()
        for a in (self.X, self.y, self.yc, self.m0, self.tp.astype("int64"), self.date.astype("int64")):
            hh.update(np.ascontiguousarray(a).tobytes())
        self.key = f"{h}|{feat}|{int(extra)}|{int(cols8)}|{hh.hexdigest()}" + ("" if scope == "dev" else f"|{scope}")

    def target(self, kind: str):
        """ln-цель и маска валидных строк (конечная цель)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            if kind == "abs":
                t = np.log(self.y + 1e-10)
            elif kind == "avg":
                t = np.log(self.yc + 1e-10)
            elif kind == "rel":
                t = np.log(self.y + 1e-10) - np.log(self.m0)
            else:
                raise ValueError(kind)
        return t, np.isfinite(t)

    def back(self, kind: str, yhat, idx):
        """Прогноз уровня RV из ln-прогноза; rel: rv_m0·exp(ŷ)."""
        f = np.exp(yhat)
        if kind == "rel":
            f = self.m0[idx] * f
        return np.clip(f, 1e-10, None)

    def test(self, Y: int, valid) -> np.ndarray:
        idx = np.flatnonzero(self.year == Y)
        assert valid[idx].all(), "тестовые строки без цели/rv_m0 (шаг %d)" % Y
        return idx

    def block(self, b: int, valid):
        """Блок b: обучение — пары с t⁺ ≤ 31.12.(b−1); валидация — пары даты в b с t⁺ ≤ 31.12.b."""
        tr = np.flatnonzero((self.tp <= np.datetime64(END(b - 1))) & valid)
        va = np.flatnonzero((self.year == b) & (self.tp <= np.datetime64(END(b))) & valid)
        assert len(tr) and len(va) and self.tp[tr].max() <= np.datetime64(END(b - 1))
        return tr, va

    def diss(self, Y: int, valid):
        """Разбиение X0: обучение — год t < Y−1, валидация — год t = Y−1, без очистки по t⁺."""
        return np.flatnonzero((self.year < Y - 1) & valid), np.flatnonzero((self.year == Y - 1) & valid)

    def full(self, Y: int, valid) -> np.ndarray:
        """Дообучение: все пары с t⁺ ≤ 31.12.(Y−1)."""
        idx = np.flatnonzero((self.tp <= np.datetime64(END(Y - 1))) & valid)
        assert self.tp[idx].max() < np.datetime64(pd.Timestamp(Y, 1, 1))
        return idx

    def blocks(self, Y: int) -> list:
        """Годы внутренних блоков: K = min(3, Y−2016) лет Y−K…Y−1 (хронологически)."""
        K = min(3, Y - 2016)
        return list(range(Y - K, Y))
