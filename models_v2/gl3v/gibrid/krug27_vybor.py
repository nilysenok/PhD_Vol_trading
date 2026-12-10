"""К30: выбор и блокировка правил до оценки Г25а."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from . import metr, puti
from .krug1 import GOR

DATA = puti.REPO / "data/regen/gl3v_gibrid"
DOC = puti.REPO / "docs/plany/gibrid/krug_27"
CARD = DOC.parent / "kartochki/K30_krug27.md"
KEY = ["ticker", "date"]
PROXY = ["f_harj", "f_xgb_opora_exp", "f_st_exp"]
COMMON = KEY + ["tp", "rv", "s_rang252"]
RULES = ("unit", "r", "b", "h")
SELECTION = "VYBOR.json"


def panel(h, period, columns, filters=None):
    f = DATA / "panel_r" / f"PANEL_R_{period}_h{h}.parquet"
    return pd.read_parquet(f, columns=columns, filters=filters)


def training(h, period):
    stop = pd.Timestamp("2017-01-01")
    early = panel(h, "PRED2017", COMMON + PROXY, [("tp", "<", stop)])
    if period == "T2019":
        year17 = panel(h, "full", COMMON + PROXY,
                       [("date", ">=", stop), ("tp", "<", pd.Timestamp("2018-01-01"))])
        early = pd.concat([early, year17], ignore_index=True)
    valid = (early[PROXY].gt(0) & np.isfinite(early[PROXY])).all(axis=1)
    fit = early[valid & early["rv"].gt(0) & np.isfinite(early["rv"])].copy()
    fit["P"] = np.exp(np.log(fit[PROXY]).mean(axis=1))
    return fit


def validation19(h):
    p = panel(h, "T2019", COMMON + ["f_harj", "tp_harj", "rv_harj"],
              [("date", ">=", pd.Timestamp("2018-01-01")), ("tp", "<", pd.Timestamp("2019-01-01"))])
    p = p[p["f_harj"].gt(0) & np.isfinite(p["f_harj"]) & p["rv"].gt(0) & np.isfinite(p["rv"])]
    if not (p["tp"].eq(p["tp_harj"]) & p["rv"].eq(p["rv_harj"])).all():
        raise ValueError(f"цель val2018 отличается от цели HAR-J h{h}")
    return p.assign(P=p["f_harj"])


def estimate(ratios, prior):
    return float(np.clip((ratios.sum() + 170 * prior) / (len(ratios) + 170), 0.8, 1.5))


def rank_group(rank):
    return rank.ge(0.9).map({True: "high", False: "low"}).where(rank.notna())


def fit(data, rule):
    if rule == "unit":
        return {"common": 1.0, "cells": {}}
    ratio = (data["rv"] / data["P"]).clip(upper=20)
    common = estimate(ratio, 1.0)
    if rule == "r":
        return {"common": common, "cells": {}}
    group = data["ticker"] if rule == "b" else rank_group(data["s_rang252"])
    cells = {key: estimate(values, common) for key, values in ratio.groupby(group)}
    return {"common": common, "cells": cells}


def predict(data, rule, parameters, base):
    if rule in ("unit", "r"):
        return data[base] * parameters["common"]
    group = data["ticker"] if rule == "b" else rank_group(data["s_rang252"])
    return data[base] * group.map(parameters["cells"]).fillna(parameters["common"])


def old_slices(h, period, source):
    if period == "full":
        boundary = pd.Timestamp("2016-01-01")
        return source[source["tp"].lt(boundary)], source[source["tp"].ge(boundary)]
    return source, validation19(h)


def scores_old(h, period, source):
    train, valid = old_slices(h, period, source)
    n_tickers = valid["ticker"].nunique()
    if n_tickers != 17:
        raise ValueError(f"валидация {period}/h{h}: {n_tickers} бумаг из 17")
    rows = []
    for rule in RULES:
        forecast = predict(valid, rule, fit(train, rule), "P")
        loss = pd.Series(metr.qlike(forecast, valid["rv"]), index=valid.index)
        score = loss.groupby(valid["ticker"]).mean().mean()
        rows.append(dict(period=period, h=h, rule=rule, m17=float(score),
                         train_rows=len(train), val_rows=len(valid), refit_rows=len(source),
                         train_first=str(train["tp"].min().date()), train_last=str(train["tp"].max().date()),
                         val_first=str(valid["tp"].min().date()), val_last=str(valid["tp"].max().date()),
                         refit_first=str(source["tp"].min().date()), refit_last=str(source["tp"].max().date())))
    return rows


def selection():
    scores = []
    artifact = {"card_sha256": hashlib.sha256(CARD.read_bytes()).hexdigest(), "periods": {}}
    for period in ("full", "T2019"):
        sources = {h: training(h, period) for h in GOR}
        rows = [r for h, data in sources.items() for r in scores_old(h, period, data)]
        scores.extend(rows)
        sums = pd.DataFrame(rows).groupby("rule")["m17"].sum().to_dict()
        choice = min(RULES, key=sums.__getitem__)
        artifact["periods"][period] = {
            "rule": choice, "sums_m17": sums,
            "parameters": {str(h): fit(data, choice) for h, data in sources.items()},
        }
    return artifact, pd.DataFrame(scores)


def freeze():
    artifact, scores = selection()
    decision = DOC / SELECTION
    with decision.open("x") as handle:
        json.dump(artifact, handle, indent=2)
        handle.write("\n")
    scores.to_csv(DOC / "VALIDACIYA.csv", index=False)
    return artifact
