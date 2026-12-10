"""Выбор слагаемого К32 на старых срезах без доступа к Г25а."""
from __future__ import annotations

import hashlib
import json

import pandas as pd

from . import krug26_istochniki as ext, krug27_vybor as early, metr
from .krug1 import GOR

DOC = early.DOC.parent / "krug_29"
CARD = DOC.parent / "kartochki/K32_krug29.md"
RULES = ("unit", *ext.LAYERS)
SELECTION = "VYBOR.json"


def fit(data, rule):
    if rule == "unit":
        return {"A": 0.0, "tail_rows": 0, "sum_residual": 0.0}
    tail = data[data[rule].eq(1)]
    signed = float((tail["rv"] - tail["P"]).sum())
    n = len(tail)
    return {"A": max(0.0, signed / (n + 170)) if n >= 170 else 0.0,
            "tail_rows": n, "sum_residual": signed}


def predict(data, rule, params, base):
    if rule == "unit":
        return data[base]
    return data[base] + data[rule].eq(1).astype(float) * params["A"]


def source_hash():
    return hashlib.sha256((ext.DOC / "SOURCES.json").read_bytes()).hexdigest()


def selection(source):
    labels = ext.states(source)
    scores = []
    artifact = {"card_sha256": hashlib.sha256(CARD.read_bytes()).hexdigest(),
                "source_manifest_sha256": source_hash(), "periods": {}}
    for period in ("full", "T2019"):
        sources = {}
        period_scores = []
        for h in GOR:
            source_rows = early.training(h, period)
            train, valid = early.old_slices(h, period, source_rows)
            sources[h] = ext.attach(source_rows, labels)
            train, valid = (ext.attach(p, labels) for p in (train, valid))
            if valid["ticker"].nunique() != 17:
                raise ValueError(f"{period}/h{h}: старые строки не покрывают 17 бумаг")
            for rule in RULES:
                params = fit(train, rule)
                loss = pd.Series(metr.qlike(predict(valid, rule, params, "P"), valid["rv"]), index=valid.index)
                m17 = float(loss.groupby(valid["ticker"]).mean().mean())
                period_scores.append(dict(period=period, h=h, rule=rule, m17=m17,
                                          train_rows=len(train), val_rows=len(valid), refit_rows=len(source_rows),
                                          val_tail_rows=int(valid[rule].eq(1).sum()) if rule != "unit" else 0,
                                          train_last=str(train["tp"].max().date()),
                                          val_last=str(valid["tp"].max().date()),
                                          refit_last=str(source_rows["tp"].max().date()),
                                          **params))
        scores.extend(period_scores)
        sums = pd.DataFrame(period_scores).groupby("rule")["m17"].sum().to_dict()
        choice = min(RULES, key=sums.__getitem__)
        artifact["periods"][period] = {
            "rule": choice, "sums_m17": sums,
            "parameters": {str(h): fit(data, choice) for h, data in sources.items()},
        }
    return artifact, pd.DataFrame(scores)


def freeze(source):
    artifact, scores = selection(source)
    with (DOC / SELECTION).open("x") as handle:
        json.dump(artifact, handle, indent=2)
        handle.write("\n")
    scores.to_csv(DOC / "VALIDACIYA.csv", index=False)
    return artifact
