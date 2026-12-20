"""Calendar effects are available only in the following group."""
import numpy as np


def plan(g):
    o,c,k,r = [g[key] for key in ('o','c','k','right')]
    n,m = k.shape
    out = {}
    for keys,labels in [('ABC',(g['hours']//24+3)//7),('HGJ',np.arange(n)//45)]:
        a,b,z = (np.zeros_like(k) for _ in range(3))
        starts = np.r_[0,np.flatnonzero(np.diff(labels))+1,n]
        last = np.zeros(m,bool)
        floor = np.full(m,np.nan)
        count = np.zeros(m,int)
        complete = []
        first,trend = [],[]
        for d,(start,end) in enumerate(zip(starts,starts[1:])):
            if d:
                u = starts[d-1]
                whole = np.isfinite(c[u:start]).all(0)&(labels[start]-labels[u]==1)&(d>1)
                complete.append(whole)
                first.append(o[u])
                trend.append(np.log(c[start-1]/o[u]))
                valid = whole & (c[start]>=floor)
                count = np.where(valid,count+1,0)
                floor[count>=2] = np.nan
            ext = np.zeros(m,bool)
            if d>=2:
                ext = complete[-1]&complete[-2]&(first[-1]>first[-2])
            bound = np.full(m,-np.inf)
            if d>=4:
                f = np.all(complete[-4:],axis=0)&np.isfinite(o[start])
                levels = np.cumsum(trend[-4:],axis=0)
                bound[f] = levels[:,f].min(0).round(12)
                current = levels[-1]+np.log(c[start:end]/o[start])
            for t in range(start,end):
                obs = np.isfinite(c[t])
                last &= r[t]
                last[obs] = r[t,obs]&(k[t,obs]|(last&ext)[obs])
                a[t] = last
                b[t] = k[t]&r[t]
                if d>=4:
                    b[t] &= ~(current[t-start].round(12)<bound)
                if t:
                    b[t,~obs] = b[t-1,~obs]&r[t,~obs]
                    stop = k[t-1]&~k[t]&r[t-1]&r[t]&obs
                    floor[stop] = c[t,stop]
                    count[stop] = 0
                floor[~r[t]] = np.nan
                z[t] = k[t]&r[t]&np.isnan(floor)
        out.update(zip(keys,(a,b,z)))
    return out
