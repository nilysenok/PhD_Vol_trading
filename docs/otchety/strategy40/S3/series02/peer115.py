"""Slow independent backward check of the relative-price path after the rank crossing."""
import numpy as np
import pandas as pd


def measures(g,f):
    rank = f.hh.astype(float).copy()
    rank[~f.fresh|~np.isfinite(rank)] = np.nan
    quotes = f.close.astype(float).copy()
    quotes[~f.fresh] = np.nan
    days = pd.Series(np.arange(len(f.ds))).groupby(g['month'][::9]).transform('min').to_numpy()
    triggers = np.full(f.close.shape,-1,int)
    breaks = np.zeros_like(g['k'])
    for j in range(17):
        chain = pd.Series(g['k'][:,j].astype(int))
        hits = np.where(chain.diff().fillna(chain).eq(1))[0]//9
        triggers[hits,j] = hits
        present = np.isfinite(g['c'][:,j])
        floor = pd.Series(g['l'][present,j]).rolling(45).min().shift()
        breaks[present,j] = g['c'][present,j]<floor.to_numpy()
    return rank,quotes,days,np.maximum.accumulate(triggers,axis=0),breaks


def selection(key,t,held,pending,old,g,stats):
    accept = np.zeros(17,bool)
    waiting = []
    claims = []
    for j in range(17):
        if held[j] and not pending[j] and not g['right'][t,j] and g['k'][t-1,j]:
            if key=='H':
                accept[j] = True
            elif g['right'][t-1,j]:
                waiting.append(j)
        if not held[j] and g['right'][t,j] and not g['right'][t-1,j]:
            claims.append(j)
    couples = []
    for idx,j in enumerate(claims[:len(waiting)]):
        accept[waiting[idx]] = True
        couples.append((waiting[idx],j))
    return accept,couples


def release(key,t,i,j,g,stats):
    ranks,quotes,first,triggers,breaks = stats
    yesterday = t//9-1
    b = first[yesterday+1]
    if key=='C':
        return breaks[t,i] or b<=triggers[yesterday,j]<=yesterday
    if key=='A':
        return (yesterday>=b and ranks[yesterday,j]>ranks[yesterday,i]
                and ranks[yesterday-1,j]>ranks[yesterday-1,i])
    for date in range(b-1,19,-1):
        if ranks[date-1,j]<=ranks[date-1,i] and ranks[date,j]>ranks[date,i]:
            x = quotes[date-20:yesterday+1]
            y = x[:,j]/x[:,i]
            if np.isnan(y).any():
                return False
            barrier = max(y[:20])
            return all(y[z]>barrier for z in range(20,len(y)))
    return False
