"""Aggregate open-to-close and carried gap returns and audit the completed trades."""
import numpy as np


def account(o, c, div, held, fee=.0005):
    n, m = o.shape
    valid = np.isfinite(o)
    if n % 9 or not np.array_equal(valid, np.isfinite(c)) or np.any(div[~valid] != 0):
        raise ValueError('invalid session or missing price')
    carry = np.vstack((np.zeros((1, m)), held[:-1])).astype(float)
    if np.any((carry != held) & ~valid) or held.sum(1).max() > 3:
        raise ValueError('invalid execution or capital')
    idx = np.arange(n)[:,None]
    last = np.maximum.accumulate(np.where(valid, idx, -1), axis=0)
    previous = np.vstack((np.full((1,m), -1), last[:-1]))
    mark = np.where(previous >= 0, c[previous, np.arange(m)], o)
    opening = np.where(valid, o, 1.)
    before = np.log(np.where(valid, (opening + div) / mark, 1.))
    after = np.log(np.where(valid, c / opening, 1.))
    g = carry * before + held * after
    costs = fee * np.abs(held - carry)

    def daily(q):
        return q.reshape(-1, 9, m).sum(axis=1)
    count = daily(valid)
    scale = 17 / 3
    return dict(P=scale*daily(held & valid)/np.maximum(count, 1),
                G=scale*daily(g), C=scale*daily(costs),
                E=scale*daily(held & (carry == 0)), M=count > 0)


def episodes(grid, execution):
    """Attribute a sale gap to the old holder and commission to each actual fill."""
    held = execution['held'].astype(bool)
    done, edge = [], []
    for j in range(held.shape[1]):
        valid = np.isfinite(grid['o'][:,j])
        pos = held[valid,j]
        entry = np.flatnonzero(pos & ~np.r_[False,pos[:-1]])
        sell = np.flatnonzero(~pos & np.r_[False,pos[:-1]])
        o = grid['o'][valid,j]
        c = grid['c'][valid,j]
        d = grid['div'][valid,j]
        wealth = np.cumsum(np.log1p(d/o))
        for k,a in enumerate(entry):
            if k < len(sell):
                b = sell[k]
                value = np.log(o[b]/o[a]) + wealth[b]-wealth[a] - .001
                done.append(value * 100 / 3)
            else:
                value = np.log(c[-1]/o[a]) + wealth[-1]-wealth[a] - .0005
                edge.append(value * 100 / 3)
    tail = int(np.ceil(len(done)*.05))
    return dict(closed=len(done), edge=len(edge), edge_pp=sum(edge),
                total_pp=sum(done)+sum(edge), without_top_5_pp=sum(sorted(done, reverse=True)[tail:])+sum(edge),
                top_count=tail, orders=int(np.count_nonzero(execution['orders'])),
                filled=int(np.count_nonzero(execution['fills'])))
