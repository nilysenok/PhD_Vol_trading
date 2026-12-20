import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win


def signals(g):
    low,high,c = [g[k] for k in ('l','h','c')]
    eligible = np.zeros_like(g['k'])
    a,b,d = np.zeros((3,*eligible.shape),bool)
    peak = np.zeros_like(c)
    for j in range(17):
        t = np.flatnonzero(np.isfinite(c[:,j]))
        complete = np.repeat(np.isfinite(c[:,j]).reshape(-1,9).all(1),9)
        s = complete[t]&g['end'][t]&g['k'][t,j]&(np.arange(len(t))>=46)
        u = t[s]
        eligible[u,j] = True
        i = np.where(s)[0]
        lo = win(low[t,j],9).min(1)
        hi = win(high[t,j],9).max(1)
        r = np.diff(np.log(c[t,j]))
        a[u,j] = (lo[i-8]<lo[i-17])&((hi-lo)[i-8]>(hi-lo)[i-17])
        peak[u,j] = hi[i-8]
        b[u,j] = (win(r,9)[i-9]>0).sum(1)>=5
        scale = np.sqrt((np.minimum(0,win(r,45)[i-46])**2).mean(1))
        d[u,j] = (lo[i-17]>lo[i-26])&(np.log(lo[i-17]/c[u,j])>scale)
    return dict(ok=eligible,A=a,B=b,C=d,peak=peak)


def resize(g,events,key,held,delays):
    w = held.astype(float)
    notes = []
    for j in range(17):
        orders = np.diff(held[:,j].astype(int),prepend=0)
        sales = np.r_[np.where(orders<0)[0],len(held)]
        for t,stop in zip(np.flatnonzero(orders>0),sales):
            floor = None
            checks = requests = done = 0
            for i in np.arange(t//9*9+8,stop,9):
                if not events['ok'][i,j]:
                    continue
                checks += 1
                if floor is None:
                    if not events['C' if key=='C' else 'A'][i,j]:
                        continue
                elif key!='B' or not (events['B'][i,j] and g['c'][i,j]>floor):
                    continue
                requests += 1
                u = i+(delays[int(floor is None)] if delays else 0)
                if u>=stop or not np.isfinite(g['o'][u,j]):
                    continue
                done += 1
                if floor is None:
                    floor = events['peak'][i,j]
                    w[u:stop,j] = .5
                else:
                    w[u:stop,j] = 1.
                    break
            notes.append((j,t,checks,requests,done))
    return w,np.array(notes)
