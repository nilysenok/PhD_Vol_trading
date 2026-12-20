"""Vectorized signals and count-matched replacement pairs."""
import numpy as np
import pandas as pd


def measures(g,f):
    good = np.zeros_like(g['k'])
    high = np.zeros_like(g['k'])
    mu = np.zeros_like(f.close)
    for j in range(17):
        t = np.flatnonzero(np.isfinite(g['o'][:,j]))
        floor = pd.Series(g['l'][t,j]).rolling(45).min()
        x = pd.Series((floor>floor.shift(45)).values,index=t)
        good[:,j] = x.reindex(range(len(g['k']))).ffill().eq(True)
        edge = pd.Series(g['h'][t,j]).shift().rolling(50).max().values
        high[t,j] = g['c'][t,j]>edge
        for d in np.flatnonzero(f.reset&f.row):
            prices = f.close[:d,j][f.fresh[:d,j]]
            if len(prices)>=22:
                mu[d,j] = np.median(np.diff(np.log(prices[-22::7])))
            else:
                mu[d,j] = -np.inf
    return good,high,np.round(mu,12)


def selection(key,t,held,pending,old,g,stats):
    grow,high,values = stats
    right = g['right'][t]
    eligible = held&~right&~pending&g['k'][t-1]
    count = 0
    if key=='A':
        eligible &= grow[t-1]
    if key=='B':
        scores = values[t//9]
        new = right&~g['right'][t-1]&g['k'][t-1]&~held
        claim = np.flatnonzero(new)
        incumbents = np.flatnonzero(eligible)
        claim = claim[np.argsort(-scores[claim],kind='stable')]
        sellers = incumbents[np.argsort(scores[incumbents],kind='stable')]
        for i,j in zip(sellers,claim):
            count += 1
            if scores[j]-.001>scores[i]:
                eligible[i] = False
    return eligible,count
