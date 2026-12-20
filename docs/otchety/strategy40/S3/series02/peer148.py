import numpy as np
import pandas as pd


def schedule(d):
    c = pd.DataFrame(d['c']).where(d['fresh'])
    trend = c.rolling(5).min().diff().gt(0).to_numpy()
    valid = (c.rolling(6).count()==6).to_numpy()
    gain = (c/c.shift(5)).to_numpy()
    x = d['hh'].round(12)
    out = {}
    seen = {}
    for key in 'HPGQABC':
        used = set()
        last = -1
        rights = np.zeros_like(d['k'])
        moves = np.zeros(len(x),bool)
        for i in np.where(d['row'])[0]:
            t = i-1
            universe = sorted(np.flatnonzero(d['fresh'][t]&np.isfinite(x[t])&(x[t]>0)),
                              key=lambda j:-x[t,j])
            if key=='A':
                test = any(trend[t,j] and j not in used and d['k'][t,j] and d['passed'][t,j]
                           for j in universe)
            elif key=='B':
                test = any(d['k'][t-1,j] and not d['k'][t,j] for j in used)
            elif key=='C':
                z = [j for j in universe if valid[t,j]]
                test = False
                if z:
                    scores = np.round(gain[t,z]/np.median(gain[t,z]),12)
                    winner = min(j for v,j in zip(scores,z) if v==scores.max())
                    if z[0]==winner:
                        test = winner!=last
                        last = winner
            else:
                index = d['month'] if key in 'PQ' else d['week']
                test = index[i]!=index[t]
            if test or not d['row'][t]:
                moves[i] = True
                retain = {j for j in used if d['k'][t,j] and key in 'HPA'}
                rank = [j for j in universe if j not in retain][:3-len(retain)]
                used = retain|{j for j in rank if d['passed'][t,j]}
            rights[i,list(used)] = True
        out[key],seen[key] = rights,moves
    return out,seen
