"""Look up past realized switches on the baseline and price tests for the assigned pair."""
import numpy as np
import author70
from rules115 import selection as pairs


def measures(g,f):
    w = author70.execute(g['o'],g['k'],g['right'],g['month'],1,1,False)
    n = len(f.ds)
    previous = np.zeros((n,17,17,3),bool)
    applied = np.zeros_like(previous)
    enter = np.zeros((n,17,17,2),bool)
    sell = np.zeros((n,17,17),bool)
    dates = np.flatnonzero(f.reset&f.row)
    prices = np.where(f.fresh,f.close,np.nan)
    valid = f.fresh & f.passed & np.isfinite(f.hh)
    history = {}
    for d,end in zip(dates,np.r_[dates[1:],n]):
        t = 9*d
        out,new = f.seat[d-1]&~f.seat[d],f.seat[d]&~f.seat[d-1]
        for i in np.flatnonzero(out):
            for j in np.flatnonzero(new):
                ratio = prices[:end,j]/prices[:end,i]
                shared = np.where(valid[:d,i]&valid[:d,j])[0]
                if len(shared):
                    enter[d:end,i,j,0] = ratio[d-1:end-1]>ratio[shared[-1]]
                previous[d,i,j,0] = applied[d,i,j,0] = True
                before = history.get((i,j),[])
                reverse = history.get((j,i),[])
                if before or reverse:
                    previous[d,i,j,1] = applied[d,i,j,1] = True
                    start = min(before+reverse)[0]-1
                    relative = prices[:end,i]/prices[:end,j]
                    floor = np.fmin.accumulate(relative[start:end])
                    sell[d:end,i,j] = relative[d-1:end-1]<floor[d-2-start:end-2-start]
                prior = []
                for a,purchase in before:
                    expired = np.where(~f.seat[a:d,j])[0]
                    if len(expired):
                        prior.append((a,purchase,a+expired[0]))
                if prior:
                    previous[d,i,j,2] = True
                    a,b,e = prior[-1]
                    sequence = ratio[b:e]
                    rise = np.where(sequence>ratio[a-1])[0]
                    if len(rise) and (sequence[rise[0]+1:]<=ratio[a-1]).any():
                        applied[d,i,j,2] = True
                        enter[d:end,i,j,1] = ratio[d-1:end-1]>ratio[a-1]
                if not applied[d,i,j,2]:
                    enter[d:end,i,j,1] = True
        held = w['held'][t-1]
        old = np.where(out&held&g['k'][t-1])[0]
        added = np.where(new&~held)[0]
        for i,j in zip(old,added):
            exits = np.flatnonzero(w['fills'][t:end*9,i]<0)
            buys = np.flatnonzero(w['fills'][t:end*9,j]>0)
            if (len(exits) and len(buys) and exits[0]<buys[0] and
                    f.fresh[d-1,j] and f.fresh[d-1,i]):
                history.setdefault((i,j),[]).append((d,(t+buys[0])//9))
    return previous,applied,enter,sell


def selection(key,t,held,pending,old,g,stats):
    keep,matched = pairs(key,t,held,pending,old,g,stats)
    for i,j in matched:
        keep[i] = key=='B' and stats[1][t//9,i,j,1]
    return keep,matched


def release(key,t,i,j,g,stats):
    return stats[3][t//9,i,j]


def authorize(key,t,i,j,g,stats):
    return key not in 'AC' or stats[2][t//9,i,j,int(key=='C')]
