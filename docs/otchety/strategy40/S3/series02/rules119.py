"""One revocable decision per newly granted seat, evaluated after the next session."""
import numpy as np
import author70


def plan(f,g):
    k = g['k']
    held = author70.execute(g['o'],k,g['right'],g['month'],1,1,False)['held']
    onset = np.maximum.accumulate(np.where(k&~np.vstack([np.zeros((1,17),bool),k[:-1]]),
                                          np.arange(len(k))[:,None],-1),axis=0)
    signal = k.copy()
    right = {key:g['right'].copy() for key in 'ABCH'}
    months = np.flatnonzero(f.row&f.reset)
    previous = -1
    events = []
    for order,(d,stop) in enumerate(zip(months,np.r_[months[1:],len(f.ds)])):
        t,end = d*9,stop*9
        old,new = f.seat[d-1],f.seat[d]
        exits = np.flatnonzero(old&~new&~held[t-1])
        challengers = new&~old&~held[t-1]
        if order>=2:
            challengers &= ~f.seat[months[order-2]]
        if previous>=0:
            challengers[previous] = False
        rank = np.argsort(-f.hh[d-1],kind='stable')[3:]
        previous = next((j for j in rank if not old[j] and not new[j] and
                         f.passed[d-1,j] and np.isfinite(f.hh[d-1,j])),-1)
        for q,(i,j) in enumerate(zip(exits,np.flatnonzero(challengers))):
            start = np.flatnonzero(k[t:end,j]&np.isfinite(g['o'][t:end,j]))
            if not len(start):
                continue
            u = start[0]+t
            limit = (u//9+2)*9
            signal[t:min(end,limit),j] = False
            if limit>=end:
                continue
            cancel = np.any(np.isfinite(g['o'][u:limit,j]) &
                            (~k[u:limit,j]|(g['c'][u:limit,j]<g['l'][u,j])))
            events.append((u,i,j,limit,int(cancel)))
            if not cancel:
                continue
            lows = g['l'][:t,i]
            base = lows[np.isfinite(lows)][-45:]
            closes = g['c'][:limit,i]
            seen = closes[np.isfinite(closes)]
            backup = previous
            restore = {'A':i if onset[u,j]>=t else -1,
                       'B':backup if q==0 and backup>=0 and k[limit-1,backup] and onset[limit-1,backup]<u else -1,
                       'C':i if len(base)==45 and len(seen) and seen[-1]>=base.min() else -1}
            for key,issuer in restore.items():
                if issuer>=0:
                    right[key][limit:end,j] = False
                    right[key][limit:end,issuer] = True
    return right,signal,np.array(events,int).reshape(-1,5)
