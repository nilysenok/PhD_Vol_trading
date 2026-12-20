import numpy as np
import peer70
from peer146 import features


def plan(g):
    return {k:g['k']&g['right'] for k in 'HPGMABC'}


def execute(g,key,delays,target):
    q = peer70.execute(g['o'],target,g['right'],g['month'],*delays)
    n,m = target.shape
    events = np.zeros((n,3,m),bool)
    result = {k:v.copy() for k,v in q.items()}
    w = np.zeros_like(target,float)
    for j in range(m):
        size = 0.
        use_short = False
        previous = False
        for t in np.flatnonzero(q['held'][:,j]|(q['fills'][:,j]<0)):
            p = g['o'][t,j]
            if q['fills'][t,j]>0:
                initial = p
                purchase = t
                charge = -.001
                size = .5 if key in 'BG' else 1.
                use_short = key in 'HAM' or (key=='C' and previous)
                events[t,0,j] = use_short
                change = cut = -1
                above = 0
            elif size and np.isfinite(p):
                charge += np.log1p(g['div'][t,j]/p)
            if q['fills'][t,j]<0:
                if size:
                    previous = np.round(np.log(p/initial)+charge,10)<0
                else:
                    result['fills'][t,j] = 0
                size = 0.
                continue
            if cut>=0 and t>=cut and np.isfinite(p):
                events[t,2,j] = True
                size = .5 if key=='M' else 0.
                if not size:
                    previous = np.round(np.log(p/initial)+charge,10)<0
                    result['fills'][t,j] = -1
                cut = -1
            if t==change:
                end = t-1 if t%9==0 else t-2
                if np.isfinite(p) and g['month'][t]==g['month'][mark] and all(target[mark:end+1,j]):
                    size = 1.
                    events[t,1,j] = True
            w[t,j] = size
            if not size or (cut>=0 and key!='M'):
                result['orders'][t,j] = 0
            if not size:
                result['held'][t,j] = 0
                continue
            if t%9!=8 and not q['held'][t+1,j]:
                continue
            if not np.isfinite(p):
                continue
            close = g['c'][t,j]
            above = above+1 if close>initial else 0
            if use_short and g['low'][t,j]:
                use_short = False
                cut = t+delays[1]+int(t%9!=8)
                if key!='M':
                    result['orders'][t,j] = -1
            elif key=='A' and use_short and above==9:
                use_short = False
                events[t,1,j] = True
            if key=='B' and change<0 and close>1.001*initial and g['high'][t,j] and target[t,j]:
                events[t,0,j] = True
                mark = t
                change = t+delays[0]+int(t%9!=8)
    return dict(result,events=events),w
