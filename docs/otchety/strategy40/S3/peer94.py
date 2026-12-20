import numpy as np
import pandas as pd


def stable(block):
    points = []
    for j in range(2,len(block)-2):
        section = list(block[j-2:j+3])
        if min(section)==block[j] and section.count(block[j])==1:
            points.append(j)
    if len(points)<2:
        return False
    last = points[-1]
    return (last<=len(block)-6 and block[points[-2]]<block[last]
            and not any(p<=block[last] for p in block[last+1:]))


def plan(f,g):
    gate = np.zeros_like(g['o'],bool)
    for j in range(gate.shape[1]):
        use = np.isfinite(g['h'][:,j])
        high = pd.Series(g['h'][use,j]).rolling(20).max().shift()
        gate[use,j] = g['c'][use,j]>high.to_numpy()
    idx = g['lag_index']
    accept = dict.fromkeys('BCP')
    for k in accept:
        accept[k] = np.ones_like(f.fresh)
    for d in range(len(idx)):
        if d<39 or not all(g['aligned'][d-39:d+1]) or stable(idx[d-39:d+1]):
            gate[9*d:9*(d+1)] = True
        if d<20 or not all(g['aligned'][d-20:d+1]):
            continue
        bullish = idx[d]>idx[d-20]
        accept['P'][d] = bullish
        if bullish and d>=21:
            rising = [f.close[d-1,i]>f.close[d-21,i] for i in range(gate.shape[1])
                      if f.fresh[d-1,i] and f.fresh[d-21,i]]
            if len(rising)>=12 and sum(rising)*2<len(rising):
                accept['B'][d] = False
        r = np.log(idx[d-19:d+1]/idx[d-20:d])
        if sum(r[10:])>1e-12 and sum(r[10:])-sum(r[:10])>1e-12:
            accept['C'][d] = np.std(r[10:])-np.std(r[:10])<=1e-12
    accept['A'] = gate
    return {},accept
