"""K442R. Keep cumulative evidence in Decimal through the last exponential."""
from decimal import Decimal as D, localcontext
import numpy as np


def own(p,f):
    weights = np.zeros(len(p))
    with localcontext() as ctx:
        ctx.prec = 34
        one = D(1)
        for ix in p.groupby('ticker').indices.values():
            q = p.iloc[ix]
            order = np.argsort(q.tp.to_numpy())
            z = []
            acc = D(0)
            for rv,g,h in zip(q.rv.to_numpy()[order],q.H152_P22.to_numpy()[order],
                              f.to_numpy()[ix[order]]):
                if g!=h:
                    y,a,b = map(D.from_float,map(float,(rv,g,h)))
                    delta = y/a-y/b-(b/a).ln()
                    acc += (one+delta/(one+abs(delta))).ln()
                z.append(float(one-(-acc).exp()) if acc>0 else 0.)
            loc = np.searchsorted(q.tp.to_numpy()[order],q.date.to_numpy(),side='left')
            weights[ix] = np.r_[0.,z][loc]
    return weights
