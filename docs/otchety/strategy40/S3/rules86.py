import numpy as np


def measures(g,f):
    scores = np.full((len(f.ds),17,6),np.nan)
    for d in np.flatnonzero(f.reset&f.row):
        for j in range(17):
            v = f.close[:d,j][f.fresh[:d,j]][-64:]
            if len(v)<64 or not f.fresh[d-1,j]:
                continue
            p = np.log(v)
            sd = np.std(np.diff(p))
            x = np.arange(22)-10.5
            m = np.median([np.sum(p[k:k+22]*x)/885.5 for k in (0,21,42)])
            scores[d,j] = [m/sd if sd>1e-12 else np.nan,
                           p[-1]<p[-4]>p[-6],p[-1]>p[-22:-1].max(),*np.diff(p[::21])]
    return np.round(scores,10)


def selection(key,t,held,pending,old,g,stats):
    selected = g['right'][t]
    active = g['k'][t-1]
    keep = held&~selected&~pending&active
    fresh = selected&~g['right'][t-1]&active&~held
    pairs = []
    if key!='H':
        for i,j in zip(np.flatnonzero(keep),np.flatnonzero(fresh)):
            u,v = stats[t//9,[i,j]]
            accept = {'A':v[0]>u[0] and v[0]>0,'B':u[1]==1 and v[2]==1,
                      'C':(v[3:]>u[3:]).all() and v[-1]>0}
            if accept[key]:
                keep[i] = False
                pairs.append((i,j))
    return keep,pairs
