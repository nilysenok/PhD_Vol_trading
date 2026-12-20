"""Recover ordered and reversed encounters from the tape up to each month."""
import numpy as np
import peer70
from peer115 import selection as pairwise


def measures(g,f):
    q = peer70.execute(g['o'],g['k'],g['right'],g['month'],1,1,False)
    shape = (len(f.ds),17,17)
    seen = np.zeros((*shape,3),bool)
    gate = seen.copy()
    buy = np.zeros((*shape,2),bool)
    sale = np.zeros(shape,bool)
    quotes = f.close.astype(float).copy()
    quotes[~f.fresh] = np.nan
    boundaries = np.r_[np.flatnonzero(f.reset&f.row),len(f.ds)]
    for idx,begin in enumerate(boundaries[:-1]):
        past = []
        for u in range(idx):
            a = boundaries[u]
            t = a*9
            _,links = pairwise('A',t,q['held'][t-1].astype(bool),np.zeros(17,bool),None,g,None)
            for x,y in links:
                if not (f.fresh[a-1,x] and f.fresh[a-1,y]):
                    continue
                fills = q['fills'][t:boundaries[u+1]*9]
                s = next(iter(np.where(fills[:,x]<0)[0]),None)
                b = next(iter(np.where(fills[:,y]>0)[0]),None)
                if s is not None and b is not None and b>s:
                    past.append((x,y,a,a+b//9))
        d = begin
        for i in np.where(f.seat[d-1]&~f.seat[d])[0]:
            for j in np.where(~f.seat[d-1]&f.seat[d])[0]:
                both = [a for x,y,a,_ in past if {x,y}=={i,j}]
                seen[d,i,j,:2] = gate[d,i,j,:2] = [True,bool(both)]
                position = [row for row in past if row[:2]==(i,j) and (~f.seat[row[2]:d,j]).any()]
                price = quotes[:,j]/quotes[:,i]
                limit = np.inf
                for day in range(d-1,-1,-1):
                    if all(f.passed[day,p] and f.fresh[day,p] and np.isfinite(f.hh[day,p]) for p in (i,j)):
                        limit = price[day]
                        break
                if position:
                    seen[d,i,j,2] = True
                    _,_,a,b = position[-1]
                    base = price[a-1]
                    rising = False
                    for day in range(b,d):
                        if not f.seat[day,j]:
                            break
                        if price[day]>base:
                            rising = True
                        elif price[day]<=base and rising:
                            gate[d,i,j,2] = True
                for now in range(d,boundaries[idx+1]):
                    buy[now,i,j,0] = price[now-1]>limit
                    buy[now,i,j,1] = not gate[d,i,j,2] or price[now-1]>base
                    if both:
                        old = quotes[both[0]-1:now,i]/quotes[both[0]-1:now,j]
                        sale[now,i,j] = old[-1]<np.nanmin(old[:-1])
    return seen,gate,buy,sale


def selection(key,t,held,pending,old,g,stats):
    kept,partners = pairwise(key,t,held,pending,old,g,stats)
    if key!='H':
        kept[:] = False
    if key=='B':
        for x,y in partners:
            kept[x] = stats[0][t//9,x,y,1]
    return kept,partners


def release(key,t,i,j,g,stats):
    return bool(stats[-1][t//9,i,j])


def authorize(key,t,i,j,g,stats):
    if key in ('F','B'):
        return True
    return stats[2][t//9,i,j,'AC'.index(key)]
