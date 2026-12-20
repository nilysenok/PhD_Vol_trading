"""Independent rolling floors, breakout levels, growth and replacement ordering."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as windows


def measures(g,f):
    grow = np.zeros_like(g['k'])
    new = np.zeros_like(g['k'])
    mu = np.zeros_like(f.close)
    for j in range(17):
        t = np.where(np.isfinite(g['c'][:,j]))[0]
        floors = windows(g['l'][t,j],45).min(1)
        grow[t[89:],j] = floors[45:]>floors[:-45]
        for gap in np.where(~np.isfinite(g['c'][:,j]))[0]:
            if gap:
                grow[gap,j] = grow[gap-1,j]
        new[t[50:],j] = g['c'][t[50:],j]>windows(g['h'][t,j],50)[:-1].max(1)
        for day in np.where(f.row&f.reset)[0]:
            t2 = np.where(f.fresh[:day,j])[0]
            if len(t2)<22:
                mu[day,j] = -np.inf
                continue
            p = f.close[t2,j]
            mu[day,j] = sorted(np.log(p[-k]/p[-k-7]) for k in (1,8,15))[1]
    return grow,new,np.round(mu,12)


def selection(key,t,held,pending,old,g,stats):
    growth,above,mu = stats
    values = mu[t//9]
    prior = g['k'][t-1]
    rights = g['right'][t]
    keep = [j for j in range(17) if held[j] and not pending[j] and prior[j] and not rights[j]]
    count = 0
    if key=='A':
        keep = [j for j in keep if growth[t-1,j]]
    if key=='B':
        competitors = [j for j in range(17) if prior[j] and rights[j] and not held[j]
                       and not g['right'][t-1,j]]
        keep.sort(key=lambda j:values[j])
        competitors.sort(key=lambda j:-values[j])
        count = min(len(keep),len(competitors))
        keep = [seller for p,seller in enumerate(keep) if p>=count or
                not values[competitors[p]]-.001>values[seller]]
    return np.isin(np.arange(17),keep),count
