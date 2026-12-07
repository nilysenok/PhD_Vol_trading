"""Опора на каждую строку панели: годовые и ранние якоря (общий файл) и отдельная оценка прогона теста 2019.

Строка — (бумага, дата t) с конечной целью горизонта h. Опора определена, если окна признаков полные и есть якорь (`anchors.anchor_of`) с ≥ 250 парами;
иначе `f` пуст, а `prichina` называет причину: `okna` | `net_yakorya` | `malo_par`. Все оценки — только по парам, закрытым к якорю (`t_max`, `tp_max` пишутся на строку).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import anchors as A, har, panel as P

NUM = ("f", "f_nof", "z", "zraw", "v_den", "v_nedelya", "v_mesyac", "v_skachok", "v_const")
COLUMNS = ("ticker", "date", "tp", "rv", "f", "f_nof", "z", "zraw", "repl", "up", "v_den", "v_nedelya", "v_mesyac", "v_skachok", "v_const",
           "n_train", "anchor", "rannij", "t_max", "tp_max", "shema", "prichina")


@dataclass
class Prep:
    """Признаки и цели горизонта h по панели `p` (одна панель — один набор регрессоров на все якоря)."""
    h: int
    spec: har.Spec
    date: np.ndarray
    tp: np.ndarray
    tk: np.ndarray
    raw: np.ndarray
    X: np.ndarray
    ok: np.ndarray
    yt: np.ndarray
    base: np.ndarray


def prep(p: pd.DataFrame, h: int, spec: har.Spec = har.SPEC) -> Prep:
    X, ok = har.regressors(p, spec)
    raw = p[f"y{h}"].to_numpy(dtype=float)
    yt = har.target_z(raw, spec)
    tp = p[f"tp{h}"].to_numpy()
    base = ok & np.isfinite(raw) & np.isfinite(yt) & ~pd.isna(tp) & ~P.defect_flags(p, h, spec.win_rows)
    return Prep(h, spec, p["date"].to_numpy(), tp, p["ticker"].to_numpy(), raw, X, ok, yt, base)


class _Out:
    """Таблица опоры по строкам `rows` (позиции в панели); заполняется оценками."""

    def __init__(self, pr: Prep, rows: np.ndarray):
        n = len(rows)
        self.pr, self.rows = pr, rows
        self.c = {k: np.full(n, np.nan) for k in NUM}
        self.c |= {"repl": np.zeros(n, bool), "up": np.zeros(n, bool), "n_train": np.zeros(n, np.int32), "rannij": np.zeros(n, np.int8),
                   "anchor": np.full(n, np.datetime64("NaT"), "datetime64[ns]"), "t_max": np.full(n, np.datetime64("NaT"), "datetime64[ns]"),
                   "tp_max": np.full(n, np.datetime64("NaT"), "datetime64[ns]"), "shema": np.full(n, "obshchij", object),
                   "prichina": np.where(pr.ok[rows], "", "okna").astype(object)}

    def put(self, pos: np.ndarray, res: dict, own: np.ndarray, anchor, rannij: int, shema: str) -> None:
        for k in NUM + ("repl", "up"):
            self.c[k][pos] = res[k]
        pr = self.pr
        self.c["n_train"][pos], self.c["rannij"][pos], self.c["shema"][pos] = len(own), rannij, shema
        self.c["anchor"][pos] = np.datetime64(anchor)
        self.c["t_max"][pos], self.c["tp_max"][pos] = pr.date[own].max(), pr.tp[own].max()
        self.c["prichina"][pos] = ""

    def frame(self) -> pd.DataFrame:
        pr, r = self.pr, self.rows
        df = pd.DataFrame({"ticker": pr.tk[r], "date": pr.date[r], "tp": pr.tp[r], "rv": pr.raw[r]})
        for k, v in self.c.items():
            df[k] = v
        return df[list(COLUMNS)]


def _rows(pr: Prep, tickers) -> np.ndarray:
    m = np.isfinite(pr.raw) & ~pd.isna(pr.tp)
    return np.flatnonzero(m if tickers is None else m & np.isin(pr.tk, list(tickers)))


def build(p: pd.DataFrame, h: int, spec: har.Spec = har.SPEC, tickers=None, pr: Prep = None) -> pd.DataFrame:
    """Общий файл опоры горизонта h: годовые якоря с 2017 года, ранние квартальные якоря 01.10.2015–31.12.2016, до 01.10.2015 опоры нет."""
    pr = pr or prep(p, h, spec)
    rows = _rows(pr, tickers)
    out = _Out(pr, rows)
    anchor, kind = A.anchor_of(pr.date[rows])
    nat = pd.isna(anchor)
    out.c["prichina"][nat & pr.ok[rows]] = "net_yakorya"
    for a in sorted(set(anchor[~nat])):
        pos_a = np.flatnonzero(anchor == a)
        k, ts = kind[pos_a[0]], pd.Timestamp(a)
        tr = np.flatnonzero(A.train_mask(k, ts, pr.date, pr.tp, pr.base, spec))
        for t in sorted(set(pr.tk[rows[pos_a]])):
            pos = pos_a[(pr.tk[rows[pos_a]] == t) & pr.ok[rows[pos_a]]]
            own = tr[pr.tk[tr] == t]
            if not len(pos):
                continue
            try:
                res = har.fit_predict(pr.X, pr.yt, own, rows[pos], spec, tr if spec.filter_scope == "all" else None)
            except har.Inadmissible as e:
                if k == "god":
                    raise har.Inadmissible(f"{t} якорь {ts.date()}: {e}") from e
                out.c["prichina"][pos] = "malo_par"
                continue
            out.put(pos, res, own, ts, int(k == "rannij"), "obshchij")
    return out.frame()


def build_t2019(p: pd.DataFrame, h: int, spec: har.Spec = har.SPEC, tickers=None, honest: bool = True, pr: Prep = None, general: pd.DataFrame = None) -> pd.DataFrame:
    """Файл опоры прогона теста 2019: строки 2018–2019 — одна оценка по парам 2014–2017 с целью ≤ 31.12.2017; строки до 31.12.2017 — честные якоря общего файла.
    `honest=False` — мутант: оценка прогона применяется и к его обучающим строкам (прогноз внутри выборки)."""
    pr = pr or prep(p, h, spec)
    rows = _rows(pr, tickers)
    yr = pr.date[rows].astype("datetime64[Y]").astype(int) + 1970
    sel = np.isin(yr, A.T19_ROWS) if honest else (yr <= max(A.T19_ROWS))
    out = _Out(pr, rows)
    tr = np.flatnonzero(A.t19_mask(pr.date, pr.tp, pr.base, spec))
    for t in sorted(set(pr.tk[rows])):
        pos = np.flatnonzero(sel & (pr.tk[rows] == t) & pr.ok[rows])
        own = tr[pr.tk[tr] == t]
        res = har.fit_predict(pr.X, pr.yt, own, rows[pos], spec, tr if spec.filter_scope == "all" else None)
        out.put(pos, res, own, A.T19_ANCHOR, 0, "T2019")
    t19 = out.frame()
    t19 = t19[sel]
    if not honest:
        return t19.reset_index(drop=True)
    gen = general if general is not None else build(p, h, spec, tickers, pr)
    gen = gen[gen["date"] <= A.T19_TRAIN_END]
    both = pd.concat([gen, t19], ignore_index=True)
    return both.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
