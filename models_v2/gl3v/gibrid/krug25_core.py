"""К28. Пересборка принятой Г22 без заданных входных рядов h22."""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pandas as pd

from . import krug16_a, krug17_a, krug21, krug22, krug7_g7
from . import pravila_kr, pravila_og, pravila_p, pravila_shir, smes

VARIANTS = {
    "G22": (),
    "G25a": ("f_lgbm",),
    "G25b": ("f_lgbm", "f_h1_lgbm", "f_h5_lgbm"),
    "G25v": ("f_lgbm", "f_h1_lgbm", "f_h5_lgbm", "f_lgbm_bs"),
}
KEYS = ["ticker", "date", "tp", "rv"]
CUTOFFS = {"full": "2022-02-24", "T2019": "2019-05-10", "Y2026": "2025-12-15"}


@contextmanager
def basis(columns):
    """Фиксирует базу A2 на время вызова в отдельном процессе."""
    old_basis, old_components = pravila_p.BAZA, smes.KOMP
    pravila_p.BAZA, smes.KOMP = tuple(columns), tuple(c[2:] for c in columns)
    try:
        yield
    finally:
        pravila_p.BAZA, smes.KOMP = old_basis, old_components


def composition(cols, variant):
    excluded = VARIANTS[variant]
    pool = [c for c in cols if c not in excluded]
    anchors = [c for c in ("f_harj", "f_lgbm", "f_lgbm_bs", "f_xgb") if c in pool]
    if "f_lgbm" in anchors and "f_lgbm_bs" in anchors:
        anchors.remove("f_lgbm_bs")
    if len(pool) != len(set(pool)) or not {"f_harj", "f_xgb"} <= set(anchors):
        raise ValueError("Повтор ряда или отсутствие HAR-J / XGBoost")
    return pool, anchors, pravila_kr.stolbcy_s(pool, 22)


def forecast(frame, cols, context, variant):
    pool, anchors, short = composition(cols, variant)
    frame = frame.drop(columns=list(VARIANTS[variant]), errors="ignore")
    with basis(anchors):
        original = krug17_a.baza17(frame, pool, context, "b", {})
        data, cfg = original["d"], original["c"]
        ticker, date, tp, rv = cfg["a"]
        e, e0 = original["E"], original["E0"]
        if short:
            log_short = pravila_kr.ln_s(data, pool, 22)
            layer = pravila_og.sloj_og(date, tp, rv, ticker, e, e0, log_short)
            layer = pravila_shir.primenit_og(
                layer, date, tp, ticker, e, e0, ("sh",)
            )
            e, e0 = layer["E"], layer["E0"]
        return krug7_g7.cepochka7(e, e0, cfg, 1, 1)[0]


def original_rows(period, h):
    return pd.read_parquet(krug22.OUT_D / f"G22_{period}_h{h}.parquet")


def same(actual, expected):
    np.testing.assert_array_equal(actual, expected)


def period_jobs(job):
    period, variant, check = job
    frame, cols = krug16_a.dannye(22, period)
    ceiling = pd.Timestamp("2026-03-02")
    if frame[["date", "tp"]].max().max() >= ceiling:
        raise ValueError("Дата ленты пересекает закрытый период")
    context = krug21.kontekst21()
    pool, anchors, short = composition(cols, variant)
    pred = forecast(frame, cols, context, variant)
    audit = []
    if check and variant != "G22":
        cutoff = pd.Timestamp(CUTOFFS[period])
        future = frame.copy()
        dates = future["date"] > cutoff
        cols_future = [c for c in cols if c.startswith("f_")]
        future.loc[dates, cols_future] = future.loc[dates, cols_future] * 5 + .01
        targets = future["tp"] > cutoff
        future.loc[targets, "rv"] = future.loc[targets, "rv"] * 7 + .02
        if not dates.any() or not targets.any():
            raise ValueError("Пустая маска будущей подмены")
        earlier = forecast(future, cols, context, variant)[~dates]
        same(earlier, pred[~dates])
        del future
        mutated = frame.copy()
        excluded = [c for c in VARIANTS[variant] if c in mutated]
        mutated[excluded] = mutated[excluded] * 15 + .03
        same(forecast(mutated, cols, context, variant), pred)
        audit.append(dict(period=period, variant=variant, cutoff=cutoff.date(),
                          earlier=int((~dates).sum()), future_x=int(dates.sum()),
                          future_y=int(targets.sum()), excluded=" ".join(excluded),
                          max_delta=0.0))
    slices = [(period, frame["date"].dt.year == 2019)] if period == "T2019" else [
        (period, frame["date"].dt.year == 2026),
        ("pul2026_2017_2025", frame["date"].dt.year < 2026),
    ] if period == "Y2026" else [(period, np.ones(len(frame), dtype=bool))]
    rows = {}
    for name, mask in slices:
        table = frame.loc[mask, KEYS].assign(f=pred[mask]).reset_index(drop=True)
        reference = original_rows(name, 22)
        pd.testing.assert_frame_equal(table[KEYS], reference[KEYS])
        if variant == "G22":
            same(table["f"], reference["f"])
        rows[name] = table
    return period, variant, rows, dict(period=period, variant=variant,
                                        pool=" ".join(pool), a2=" ".join(anchors),
                                        envelope=" ".join(short)), audit
