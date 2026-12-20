from collections import deque
import numpy as np
from statistics import median


def signals(o,h,l,c,end,div,index,aligned):
    rows = {k:[] for k in ('A','A2','B','B2','C','C2')}
    px,rel = deque(maxlen=51),deque(maxlen=51)
    days,changes,residual = [],[],[]
    e = 1e-12
    for d,valid in enumerate(aligned):
        start = 9*d
        complete = True
        for t in range(start,start+9):
            if not valid or not np.isfinite(c[t]):
                px.clear()
                rel.clear()
                complete = False
                continue
            px.append(np.log(c[t]))
            rel.append(np.log(c[t]/index[d]))
            if len(px)==51:
                for k,s in [('A',rel),('A2',px)]:
                    hist = list(s)[:-1]
                    rows[k].append((t,s[-1]>max(hist)+e and px[-1]-px[0]>e,s[-1]<min(hist)-e))
        if not complete:
            days,changes,residual = [],[],[]
            continue
        days.append((px[-1],rel[-1]))
        if len(days)>=10:
            def slope(col):
                z = [v[col] for v in days[-10:]]
                return sum((9-2*i)*(z[-1-i]-z[i]) for i in range(5))/165
            a,b = slope(0),slope(1)
            rows['C'].append((t,min(a,b)>e,min(a,b) < -e))
            rows['C2'].append((t,a>e,a < -e))
        if len(days)>=2:
            x,y = np.log(c[t]/c[t-9]),np.log(index[d]/index[d-1])
            eligible = [u/v for u,v in changes[-20:] if abs(v)>e]
            if len(changes)>=20 and len(eligible)>=10:
                residual.append(x-y*median(eligible))
            else:
                residual.clear()
            changes.append((x,y))
            if len(residual)>=5:
                r = sum(residual[-5:])
                s = sum(u for u,v in changes[-5:])
                rows['B'].append((t,r>e and s>e,r < -e))
                rows['B2'].append((t,s>e,s < -e))
    return {k:tuple(map(np.asarray,zip(*v))) for k,v in rows.items()}
