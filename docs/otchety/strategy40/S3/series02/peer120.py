"""Period lookup by pandas calendar, then locate first eligible entry per spell."""
import numpy as np
import pandas as pd


def plan(g):
    out = {k:np.zeros_like(g['k']) for k in 'ABCH'}
    dt = pd.to_datetime(g['hours'],unit='h')
    groups = [dt.to_period(freq).asi8 for freq in ('W-SUN','M')]
    for j in range(g['k'].shape[1]):
        peaks = [pd.Series(g['h'][:,j]).groupby(idx).max() for idx in groups]
        active = g['k'][:,j]&g['right'][:,j]
        delta = np.diff(np.r_[0,active,0])
        for a,b in zip(np.flatnonzero(delta==1),np.flatnonzero(delta==-1)):
            t = a+np.flatnonzero(np.isfinite(g['o'][a:b,j]))
            if not len(t):
                continue
            c,h = g['c'][t,j],g['h'][t,j]
            days = dt[t].normalize().asi8
            w,m = (data.get(key[t[0]]-1,np.nan) for data,key in zip(peaks,groups))
            entry = {'H':np.flatnonzero(days>days[0]),
                     'A':1+np.flatnonzero((c[:-1]>w)&(c[1:]>c[:-1]))}
            breaks = np.flatnonzero(c>m)
            if len(breaks):
                entry['B'] = np.flatnonzero((c>m)&(days>days[breaks[0]]))
            cross = np.flatnonzero(c>w)
            if len(cross):
                hits = (h>=w)&(days<days[cross[0]])
                if len(np.unique(days[hits]))>=2:
                    entry['C'] = cross
            for key,loc in entry.items():
                if len(loc):
                    out[key][t[loc[0]]:b,j] = True
    return out
