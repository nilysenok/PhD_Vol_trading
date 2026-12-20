"""Separate the sale-opening value from the subsequent close on the remaining half."""
import numpy as np
import author70


def plan(g):
    return dict.fromkeys('ABCHGJF',g['k']&g['right'])


def due(i,delay):
    return i+delay+int(i%9!=8)


def restore(key,h,t,r,g,j,real):
    if key=='H':
        return h+8 if h+8<len(t) else None
    if key in 'AG':
        eligible = (r>0)&(r>np.maximum.accumulate(np.r_[-np.inf,r[:-1]]))
    elif key in 'BJ':
        eligible = r>=0
    else:
        eligible = r+real>=0
    positions = np.flatnonzero(eligible[h:])
    if not positions.size:
        return None
    u = positions[0]+h
    if key=='B':
        bottom = r[:u+1].argmin()
        if bottom+1<=u-bottom:
            return None
    if key=='C':
        for s in range(u+1,len(t)):
            a = t[s]
            if (a%9==8 and a//9>t[u]//9 and np.isfinite(g['c'][a-8:a+1,j]).all()
                    and g['c'][a,j]>g['o'][a-8,j]):
                return s
        return None
    return u


def execute(g,key,delays,target):
    x = author70.execute(g['o'],target,g['right'],g['month'],*delays)
    w = x['held'].astype(float)
    cost = 0 if key=='G' else .001
    for j in range(w.shape[1]):
        first = np.where(x['fills'][:,j]>0)[0]
        end = np.r_[np.where(x['fills'][:,j]<0)[0],len(w)]
        for a,b in zip(first,end):
            t = a+np.flatnonzero(np.isfinite(g['o'][a:b,j]))
            o,c,d = [g[k][t,j] for k in ('o','c','div')]
            cash = np.r_[0,np.log1p(d[1:]/o[1:]).cumsum()]
            r = (np.log(c/o[0])+cash-cost).round(12)
            loss = np.flatnonzero(r<0)
            if (key=='H' and len(t)<9) or (key!='H' and not loss.size):
                continue
            u = 8 if key=='H' else loss[0]
            cut = np.searchsorted(t,due(t[u],delays[1]))
            if cut==len(t):
                continue
            w[t[cut]:b,j] = .5
            realized = np.round(np.log(o[cut]/o[0])+cash[cut]-cost,12)
            at = restore(key,cut,t,r,g,j,realized)
            if at is None:
                continue
            mark = t[at]
            buy = due(mark,delays[0])
            if buy>=b or not np.isfinite(g['o'][buy,j]) or g['month'][mark]!=g['month'][buy]:
                continue
            known = buy-1-int(buy%9!=0)
            if (g['right'][buy,j] and target[mark:known+1,j].all()
                and not (x['orders'][a:known+1,j]<0).any()):
                w[buy:b,j] = 1
    return x,w
