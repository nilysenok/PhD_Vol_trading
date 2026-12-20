from math import fsum
from statistics import median
import numpy as np
from itertools import combinations


def seat(d):
    x = np.round(d['hh'][-1],12)
    allow = np.isfinite(x)&d['fresh'][-1]
    pre = np.where(allow,0.,np.nan)
    sequence = np.argsort(-np.where(allow,x,-np.inf),kind='stable')
    winners = [v for v in sequence[:3] if pre[v]==0 and x[v]>0]
    pre[winners] = 1.
    chosen = pre.copy()
    incumbents = np.flatnonzero(d['right'][-1])
    departed = [v for v in sequence if v in incumbents and pre[v]==0]
    new = [v for v in winners if v not in incumbents]
    for former,challenger in zip(departed,new):
        i = len(d['c'])-1
        while i and d['right'][i-1,former]:
            i -= 1
        if d['fresh'][i,former] and d['fresh'][i,challenger]:
            def gain(j):
                return np.round(np.log(d['c'][-1,j]/d['c'][i,j]),12)
            if gain(challenger)<=gain(former):
                chosen[challenger],chosen[former] = 0.,1.
    return chosen,pre


def score(d):
    c,k = d['h1'],d['h1k']
    z = {key:np.full(17,np.nan) for key in 'AHBG'}
    z['C'],z['J'] = seat(d)
    paths,raw,shared,own = {},{}, {}, {}
    for j in np.where(d['fresh'][-1]&np.isfinite(c[-1]))[0]:
        t = np.where(np.isfinite(c[:,j]))[0]
        raw[j] = c[t,j]
        false = np.flatnonzero(~k[:,j])
        if k[-1,j] and len(false):
            times = t[t>false[-1]]
            if len(times)>=2:
                paths[j] = times
                shared[j],own[j] = [],[]
    for a,b in combinations(paths,2):
        t = np.intersect1d(paths[a],paths[b],assume_unique=True)
        if len(t)<2:
            continue
        for j,i in ((a,b),(b,a)):
            def value(j,s):
                return np.log(c[-1,j]/c[s,j])
            shared[j].append(value(j,t[0])-value(i,t[0]))
            own[j].append(value(j,paths[j][0])-value(i,paths[i][0]))
    for j,t in paths.items():
        if shared[j]:
            z['A'][j] = fsum(shared[j])/len(shared[j])
            z['H'][j] = fsum(own[j])/len(own[j])
        size = min(len(t),46)
        moves = []
        for arr in raw.values():
            if len(arr)>=size:
                p = arr[-size:]
                moves.append(fsum(np.abs(np.log(p[1:]/p[:-1]))))
        if len(moves)>=3 and median(moves)>0:
            z['B'][j] = np.log(c[-1,j]/max(c[t[-size:-1],j]))/median(moves)
            z['G'][j] = np.log(c[-1,j]/max(c[t[:-1],j]))
    return z
