"""Independent fixed-cohort C105 as-of queries, no future fill availability."""
import numpy as np
import pandas as pd
from c105_independent_context import fresh, quote, baseline


def base(ctx, i, debt=False, ablation=False):
    row, level = ctx['bars'].iloc[i], ctx['levels'].iloc[i]
    if not level.ready:
        return None
    if debt:
        return baseline(ctx, row.den)
    return dict(P=float(level.Cprev if ablation else level.P), A=float(level.A))


def cohort(contexts, own, time, debt=False, ablation=False):
    chosen = {}
    for ticker, ctx in sorted(contexts.items()):
        if ticker == own:
            continue
        i = fresh(ctx, time)
        if i is not None:
            item = base(ctx, i, debt, ablation)
            if item is not None:
                chosen[ticker] = item
    return chosen if len(chosen) >= 8 else None


def value(contexts, frozen, time, debt=False):
    values = []
    for ticker, item in frozen.items():
        ctx = contexts[ticker]
        j = fresh(ctx, time)
        if j is None:
            return np.nan
        if debt:
            w = ctx['prefix'].W.iloc[quote(ctx, time)]
            z = (w-item['W0'])/item['A']
        else:
            z = (ctx['bars'].close.iloc[j]-item['P'])/item['A']
        if not np.isfinite(z):
            return np.nan
        values.append(z)
    return float(np.median(values)) if values else np.nan


def trace(contexts, frozen, time, debt=False):
    rows = []
    for ticker,item in frozen.items():
        ctx = contexts[ticker];j = fresh(ctx,time);closed = quote(ctx,time)
        valid = j is not None
        price = (ctx['prefix'].W.iloc[closed] if debt else ctx['bars'].close.iloc[j]) if valid else np.nan
        z = (price-item['W0' if debt else 'P'])/item['A']
        rows.append(dict(peer=ticker,quote_bar=j,prefix_bar=closed,decision_time=time,
                         quote_end=ctx['bars'].decision_time.iloc[j] if valid else pd.NaT,
                         valid=valid,value=float(z),frozen_base=item))
    return rows
