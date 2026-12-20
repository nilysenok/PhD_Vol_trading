"""Use only completed period extremes known at the beginning of each active right spell."""
import numpy as np


def plan(g):
    out = {k:np.zeros_like(g['k']) for k in 'ABCH'}
    day = g['hours']//24
    week = (day+3)//7
    month = g['month']
    for j in range(g['k'].shape[1]):
        active = False
        highs = [{},{}]
        for i,c in enumerate(g['c'][:,j]):
            if not (g['k'][i,j] and g['right'][i,j]):
                active = False
            if np.isfinite(c):
                for past,group in zip(highs,(week[i],month[i])):
                    past[group] = max(past.get(group,-np.inf),g['h'][i,j])
                if not g['k'][i,j] or not g['right'][i,j]:
                    continue
                if not active:
                    begin = day[i]
                    weekly = highs[0].get(week[i]-1,np.inf)
                    monthly = highs[1].get(month[i]-1,np.inf)
                    previous = -np.inf
                    above,failures = set(),set()
                    flags = dict.fromkeys(out,False)
                    crossed = False
                    active = True
                flags['H'] = day[i]>begin
                if previous>weekly and c>previous:
                    flags['A'] = True
                if c>monthly:
                    above.add(day[i])
                    flags['B'] = len(above)>=2
                if not crossed:
                    if c>weekly:
                        crossed = True
                        flags['C'] = len(failures-{day[i]})>=2
                    elif g['h'][i,j]>=weekly:
                        failures.add(day[i])
                previous = c
            if active:
                for key in out:
                    out[key][i,j] = flags[key]
    return out
