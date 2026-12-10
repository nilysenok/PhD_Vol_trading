"""Pure as-of peer benchmarks. Never orders, hedges or future fill filters."""
import numpy as np
import pandas as pd
from c105_context import at, fresh, baseline


def own_base(context, index, debt=False, ablation=False):
    row, level = context['bars'].iloc[index], context['levels'].iloc[index]
    if not level.ready:
        return None
    if debt:
        return baseline(context, row.den)
    return dict(P=float(level.Cprev if ablation else level.P), A=float(level.A))


def select(contexts, ticker, time, debt=False, ablation=False):
    selected, evidence = {}, []
    for peer, context in sorted(contexts.items()):
        if peer == ticker:
            continue
        j = fresh(context, time)
        if j is None:
            continue
        base = own_base(context, j, debt, ablation)
        if base is None:
            continue
        selected[peer] = base
        evidence.append(dict(peer=peer, quote_bar=j,
            quote_end=context['bars'].decision_time.iloc[j], **base))
    return (selected if len(selected) >= 8 else None), evidence


def statistic(contexts, selected, time, debt=False):
    values, evidence = [], []
    for ticker, base in selected.items():
        context = contexts[ticker]
        j = fresh(context, time)
        if j is None:
            return np.nan, evidence
        quote = context['bars'].iloc[j]
        closed = at(context, time)
        if debt:
            price = context['prefix'].W.iloc[closed]
            value = (price-base['W0'])/base['A']
        else:
            value = (quote.close-base['P'])/base['A']
        if not np.isfinite(value):
            return np.nan, evidence
        values.append(value)
        evidence.append(dict(peer=ticker, quote_bar=j, quote_end=quote.decision_time,
            prefix_bar=closed, prefix_end=context['bars'].decision_time.iloc[closed],
            value=float(value), decision_time=pd.Timestamp(time)))
    return (float(np.median(values)) if values else np.nan), evidence
