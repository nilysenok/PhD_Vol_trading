import numpy as np
import author70
from rules146 import features


def plan(g):
    return dict.fromkeys('ABCPHMG',g['k']&g['right'])


def execute(g,key,delays,target):
    x = author70.execute(g['o'],target,g['right'],g['month'],*delays)
    n,m = target.shape
    events = np.zeros((n,3,m),bool)
    w = x['held'].astype(float)
    if key in 'BG':
        w *= .5
    for j in range(m):
        past = False
        begin = np.where(x['fills'][:,j]>0)[0]
        end = np.r_[np.where(x['fills'][:,j]<0)[0],n]
        for a,b in zip(begin,end):
            p = g['o'][a,j]
            idx = np.arange(a,b)
            t = idx[np.isfinite(g['o'][idx,j])]
            observed = t[t+(t%9!=8)<b]
            c = g['c'][observed,j]
            stop = b
            if key=='B':
                want = np.flatnonzero(g['high'][observed,j]&(c>1.001*p)&target[observed,j])
                if len(want):
                    i = observed[want[0]]
                    events[i,0,j] = True
                    u = i+delays[0]+int(i%9!=8)
                    known = u-1-int(u%9!=0)
                    if (u<b and np.isfinite(g['o'][u,j]) and g['month'][i]==g['month'][u]
                            and target[i:known+1,j].all()):
                        w[u:b,j] = 1.
                        events[u,1,j] = True
            if key in 'AHM' or (key=='C' and past):
                events[a,0,j] = True
                hit = observed[g['low'][observed,j]]
                mark = hit[0] if len(hit) else n
                if key=='A' and len(observed)>=9:
                    ok = np.lib.stride_tricks.sliding_window_view(c>p,9).all(1)
                    if ok.any() and observed[8:][ok][0]<mark:
                        events[observed[8:][ok][0],1,j] = True
                        mark = n
                if mark<n:
                    if key!='M':
                        x['orders'][mark:b,j] = 0
                        x['orders'][mark,j] = -1
                    due = mark+delays[1]+int(mark%9!=8)
                    at = np.searchsorted(t,due)
                    if at<len(t):
                        stop = t[at]
                        events[stop,2,j] = True
                        w[stop:b,j] = .5 if key=='M' else 0
                        if key!='M':
                            x['fills'][stop,j] = -1
                            if b<n:
                                x['fills'][b,j] = 0
                            x['held'][stop:b,j] = False
            if key=='C' and stop<n:
                u = np.arange(a+1,stop+1)
                u = u[np.isfinite(g['o'][u,j])]
                r = np.log(g['o'][stop,j]/p)+np.log1p(g['div'][u,j]/g['o'][u,j]).sum()-.001
                past = np.round(r,10)<0
    return dict(x,events=events),w
