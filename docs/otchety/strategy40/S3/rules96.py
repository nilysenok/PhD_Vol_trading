from liquid import prepare,manifest,o,demand
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win


def core(t,h,l,c,v,k):
    n = len(t)
    keys = ('A','B','C','A2','B2','C2')
    go = dict.fromkeys(keys)
    i = np.arange(n)
    length = np.minimum(i-np.maximum.accumulate(np.where(k,-1,i)),18)
    pos = i[:,None]-np.arange(18)
    keep = pos>=(i-length+1)[:,None]
    ok = {'A':(~keep | (v[pos]>0)).all(1)}
    stock = np.sign(np.diff(c,prepend=c[0]))
    ok['B'] = np.r_[np.zeros(26,bool),(win(v,27)>0).all(1)]
    up = win(l,9).min(1)
    lift = up[18:]>up[9:-9]
    full = np.flatnonzero(np.bincount(t//9)==9)
    j = np.searchsorted(full,t//9)
    ok['C'] = j>=5
    rows = np.searchsorted(t,9*win(full,5))[:,:,None]+np.arange(9)
    group = rows.reshape(-1,45)
    lo = l[group].min(1)
    span = h[group].max(1)-lo
    bins = np.clip(np.floor(5*(c[group]-lo[:,None])/np.where(span>0,span,1)[:,None]),0,4)
    ok['C'][j>=5] &= (v[group]>0).all(1)[j[j>=5]-5]
    for name,q in [('',v),('2',np.ones_like(v))]:
        half = q[pos]*keep
        go['A'+name] = 2*(half*(c[pos]<c[:,None])).sum(1)>=half.sum(1)
        flow = np.divide(9*q[9:],win(q[:-1],9).sum(1),out=np.zeros(n-9),
                         where=win(q[:-1],9).sum(1)>0)*stock[9:]
        strength = win(flow,9).sum(1)
        go['B'+name] = np.r_[np.ones(26,bool),~(lift&(strength[9:]<strength[:-9]-1e-10))]
        bucket = np.stack([(q[group]*(bins==x)).sum(1) for x in range(5)],1)
        level = lo+(bucket.argmax(1)+.5)*span/5
        now = level[np.maximum(0,j-5)]
        go['C'+name] = (c>now)&(np.roll(c,1)<=now)
    return go,ok


def evaluate(g,fn,scale):
    result = {}
    seen = dict.fromkeys('ABC',0)
    total = 0
    for j,key in enumerate(o.T):
        t = np.flatnonzero(np.isfinite(g['o'][:,j]))
        x = tuple(g[s][t,j] for s in ('h','l','c'))
        z = np.nan_to_num(g['v'][t,j])*(5000 if key=='VTBR' else 1)
        units = np.rint(z)
        np.testing.assert_allclose(z,units,atol=1e-6,rtol=0)
        np.testing.assert_array_equal(units,g['raw'][t,j])
        k = g['k'][t,j]
        go,ok = fn(t,*x,units,k)
        if scale:
            alt,_ = fn(t,*x,units*8,k)
            for s in go:
                np.testing.assert_array_equal(go[s],alt[s])
        mask = k&g['right'][t,j]
        total += mask.sum()
        for s in go:
            if s not in result:
                result[s] = np.zeros_like(g['k'])
            result[s][t,j] = k&(~ok[s[0]]|go[s])
        for s in ok:
            seen[s] += int((ok[s]&mask).sum())
    for s,qty in seen.items():
        demand(qty>=.9*total and total,'window coverage')
        if 'windows' in manifest:
            pair = [qty,int(total)]
            demand(manifest['windows'].setdefault(s,pair)==pair,'windows')
    return {},result


def plan(f,g):
    return evaluate(g,core,True)
