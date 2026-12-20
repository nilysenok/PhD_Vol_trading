import numpy as np
import peer70


def features(g):
    money = g['c']*g['v']
    ix = np.full(money.shape,-1,int)
    t = np.arange(len(money))
    limit = t-2+(t%9==0)
    for j in range(money.shape[1]):
        available = np.flatnonzero(money[:,j]>0)
        if not len(available):
            continue
        p = available.searchsorted(limit,side='right')-1
        choose = (p>=0)&(limit-available[p]<9)
        ix[choose,j] = available[p[choose]]
    q = np.zeros_like(money)
    rows,cols = np.where(ix>=0)
    q[rows,cols] = np.clip(.02*money[ix[rows,cols],cols]/1000000,0,1)
    return dict(turnover=money,observed=ix,q=np.round(q,12))


def plan(g):
    return dict.fromkeys('GHABC',np.logical_and(g['right'],g['k']))


def size(g,x,key):
    out = np.zeros_like(g['c'])
    for j in range(out.shape[1]):
        u = None
        start = -4
        for t in range(len(out)):
            if x['orders'][t,j]>0:
                u = t
            if not x['held'][t,j]:
                continue
            if x['fills'][t,j]>0:
                start,source = t,u
                out[t,j] = 1/3 if key=='H' else g['q'][t,j]
                continue
            out[t,j] = out[t-1,j]
            if t-start>2:
                continue
            when = t-(2 if t%9 else 1)
            if (not g['right'][t,j] or g['month'][t]!=g['month'][start] or
                (~g['k'][source:when+1,j]).any() or -1 in x['orders'][source:when+1,j]):
                start = -4
                continue
            if np.isnan(g['o'][t,j]):
                continue
            if key=='H':
                out[t,j] += 1/3
            if key=='A':
                out[t,j] = min(out[t,j]+g['q'][t,j],1)
            if key=='B' and g['c'][when,j]>g['c'][source,j] and round(out[t,j]*1e12)+round(g['q'][t,j]*1e12)>=10**12:
                out[t,j] = 1
    return out


def execute(g,k,delays,target):
    args = (g['o'],g['k'],g['right'],g['month'],*delays,False)
    if k in 'ABH':
        x = peer70.execute(*args)
        return x,size(g,x,k)
    cuts = np.zeros_like(g['k'])
    class Orders(peer70.PositionQueue):
        def fill_opening(self,t):
            prev = cuts[t-1]
            due = (self.sell_at>=0)&(self.sell_at<=t)&self.position
            first = due & ~prev & self.right[t] & np.isfinite(self.open[t])
            self.sell_at[first] = t+2
            if k=='C' and t:
                early = prev & (g['q'][t]>=.5)
                self.sell_at[early] = t
            super().fill_opening(t)
            cuts[t] = (prev|first)&self.position
    x = Orders(*args).run()
    return x,np.where(cuts,.5,x['held'].astype(float))
