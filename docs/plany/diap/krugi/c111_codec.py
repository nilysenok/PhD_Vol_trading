"""Lossless phase1 moment/witness publication; no source or market replay."""

import hashlib
import json

from c111_models import Snapshot, assemble, select_rows
from c111_values import (DataError, decode_int, encode_int, exact_keys,
                         identifier, shrink_strength, strategy_name,
                         ticker_names, timestamp)


def _bucket(value):
    return {"n": encode_int(value.n), "total_y": encode_int(value.total_y),
            "counts": [[encode_int(w), encode_int(a), encode_int(n)]
                       for w, a, n in value.counts]}


def _paper(value):
    return {"sample_id": value.sample_id, "ticker": value.ticker,
            "signal_time": value.signal_time.isoformat(),
            "label_end": value.label_end.isoformat(), "cell": list(value.cell),
            "W": encode_int(value.W), "A": encode_int(value.A),
            "Yticks": encode_int(value.Yticks)}


def encode_snapshot(snapshot):
    if type(snapshot) is not Snapshot:
        raise DataError("Snapshot required")
    return {"schema": 1, "status": snapshot.status,
            "strategy": snapshot.strategy, "cutoff": snapshot.cutoff.isoformat(),
            "lam": encode_int(snapshot.lam), "tickers": list(snapshot.tickers),
            "selected": [_paper(p) for p in snapshot.selected],
            "exclusions": [list(x) for x in snapshot.exclusions],
            "buckets": {"global": _bucket(snapshot.global_bucket),
                        "cells": [{"cell": list(c), "bucket": _bucket(b)}
                                  for c, b in snapshot.cell_buckets],
                        "ticker_cells": [{"ticker": t, "cell": list(c),
                                          "bucket": _bucket(b)}
                                         for t, c, b in snapshot.ticker_cell_buckets]}}


def _decode_witness(payload, strategy):
    if type(payload) is not list:
        raise DataError("selected must be list")
    result = []
    keys = ("sample_id", "ticker", "signal_time", "label_end", "cell",
            "W", "A", "Yticks")
    for row in payload:
        exact_keys(row, keys)
        decoded = dict(row, strategy=strategy)
        for field in ("W", "A", "Yticks"):
            decoded[field] = decode_int(row[field])
        result.append(decoded)
    return result


def _decode_exclusions(value, selected_ids):
    if type(value) is not list:
        raise DataError("exclusions must be list")
    result, seen = [], set(selected_ids)
    for pair in value:
        if type(pair) is not list or len(pair) != 2:
            raise DataError("invalid exclusion")
        sid, reason = (identifier(x) for x in pair)
        if sid in seen:
            raise DataError("duplicate or selected exclusion ID")
        seen.add(sid)
        result.append((sid, reason))
    return tuple(sorted(result))


def decode_snapshot(payload):
    exact_keys(payload, ("schema", "status", "strategy", "cutoff", "lam",
                         "tickers", "selected", "exclusions", "buckets"))
    if type(payload["schema"]) is not int or payload["schema"] != 1:
        raise DataError("invalid snapshot schema")
    strategy = strategy_name(payload["strategy"])
    cutoff = timestamp(payload["cutoff"])
    names = ticker_names(payload["tickers"])
    lam = shrink_strength(decode_int(payload["lam"]))
    witness = _decode_witness(payload["selected"], strategy)
    selected, discarded = select_rows(witness, strategy, cutoff, names)
    if discarded or len(selected) != len(witness):
        raise DataError("ineligible witness")
    exclusions = _decode_exclusions(payload["exclusions"],
                                    (p.sample_id for p in selected))
    # Pure count/sum identities from saved witnesses; no fit or teacher call.
    rebuilt = assemble(strategy, cutoff, lam, names, selected, exclusions)
    if encode_snapshot(rebuilt) != payload:
        raise DataError("noncanonical or unbound snapshot moments/witnesses")
    return rebuilt


def snapshot_bytes(snapshot):
    payload = encode_snapshot(snapshot)
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def snapshot_sha256(snapshot):
    return hashlib.sha256(snapshot_bytes(snapshot)).hexdigest()
