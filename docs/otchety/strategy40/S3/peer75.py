import numpy as np


def signals(o,h,l,c,end):
    rows = {k:[] for k in ('A','A2','B','B2','C','C2')}
    ranks = {'A':[],'A2':[]}
    z = {'B':[],'B2':[]}
    history,full = [],[]
    changes = np.log(c/o)
    for t in np.flatnonzero(np.isfinite(c)):
        if end[t] and np.isfinite(c[t-4]):
            for k in ranks:
                if k=='A' and not np.isfinite(c[t-8:t+1]).all():
                    continue
                prev = ranks[k][-5:]
                p = c[t-4]
                if len(prev)==5:
                    rows[k].append((t,p>max(prev),p<min(prev)))
                ranks[k].append(p)
        if t>=180:
            norm = np.mean(abs(changes[t-180:t:9]))
            if norm>0:
                for k in z:
                    if k=='B2' and end[t]:
                        continue
                    z[k].append((changes[t]/norm,c[t]))
                    if len(z[k])>=45:
                        s = sum(x[0] for x in z[k][-45:])
                        rows[k].append((t,s>0 and c[t]>z[k][-45][1],s<0))
        up = len(history)>=50 and c[t]>max(history[-50:])
        for k,r in (('C',0),('C2',1)):
            off = t%9==8-r and len(full)>=5 and c[t]<min(c[i-r] for i in full[-5:])
            rows[k].append((t,up,off))
        history.append(h[t])
        if end[t] and np.isfinite(c[t-8:t+1]).all():
            full.append(t)
    return {k:tuple(map(np.asarray,zip(*v))) for k,v in rows.items()}
