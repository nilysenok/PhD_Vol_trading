"""К33: адаптивная смесь с уже реализованным риском."""
import numpy as np
import pandas as pd

LAYERS = ('b22', 'r22', 'b252')
GRID = (0., .1, .25, .5)


def history_mean(p, window, minimum, pooled=False):
    out = p['f'].to_numpy(copy=True)
    groups = [(None, p)] if pooled else list(p.groupby('ticker', sort=False))
    for _, g in groups:
        history = g.groupby('tp')['rv'].agg(['sum', 'count']).sort_index()
        dates = history.index
        end = dates.searchsorted(g['date'], side='left')
        start = np.maximum(0, end - window)
        prefix = np.vstack([np.zeros(2), history[['sum', 'count']].to_numpy().cumsum(axis=0)])
        total, count = (prefix[end] - prefix[start]).T
        active = count >= minimum
        out[g.index[active]] = total[active] / count[active]
    return out


def mix(p, aux):
    f, rv = p['f'].to_numpy(), p['rv'].to_numpy()
    losses = []
    for a in GRID:
        candidate = f + a*(aux-f)
        ratio = rv / candidate
        losses.append(ratio - np.log(ratio) - 1)
    hist = pd.DataFrame(np.array(losses).T, index=p.index)
    hist['tp'] = p['tp']
    totals = hist.groupby('tp')[list(range(4))].sum().sort_index()
    counts = p.groupby('tp').size().reindex(totals.index)
    end = totals.index.searchsorted(p['date'], side='left')
    start = np.maximum(0, end-63)
    prefix = np.vstack([np.zeros(4), totals.to_numpy().cumsum(axis=0)])
    n_prefix = np.r_[0, counts.to_numpy().cumsum()]
    cost = prefix[end] - prefix[start]
    choice = cost.argmin(axis=1)
    choice[n_prefix[end]-n_prefix[start] < 170] = 0
    alpha = np.array(GRID)[choice]
    return f + alpha*(aux-f), alpha


def forecasts(p):
    p = p.sort_values(['ticker', 'date']).reset_index(drop=True).copy()
    if p[['f','rv']].isna().any().any() or (p[['f','rv']] <= 0).any().any():
        raise ValueError('Прогноз и цель должны быть положительными')
    p['G28'] = p['f']
    for layer, window, minimum, pooled in [('b22',22,10,False), ('r22',22,170,True), ('b252',252,126,False)]:
        aux = pd.Series(history_mean(p, window, minimum, pooled), index=p.index)
        ctrl = aux.groupby(p['ticker']).shift(250).fillna(p['f']).to_numpy()
        p[f'R_{layer}'] = aux
        for suffix, values in [('',aux.to_numpy()), ('_k',ctrl)]:
            name = f'G30_{layer}{suffix}'
            p[name], p[f'a_{layer}{suffix}'] = mix(p, values)
    return p


def prove_future(p, cutoff):
    original = forecasts(p)
    altered = p.copy()
    altered.loc[altered['tp'].ge(cutoff), 'rv'] *= 17
    altered.loc[altered['date'].gt(cutoff), 'f'] *= 7
    mutated = forecasts(altered)
    cols = ['G28'] + [f'G30_{s}{k}' for s in LAYERS for k in ('','_k')]
    mask = original['date'].le(cutoff)
    np.testing.assert_array_equal(original.loc[mask,cols], mutated.loc[mask,cols])
