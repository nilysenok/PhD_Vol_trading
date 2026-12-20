import numpy as np
import pandas as pd
import peer70


def price(g):
    n,m = g['c'].shape
    scale = np.ones((n,m))
    prior = np.full_like(scale,np.nan)
    for j in range(m):
        seen = np.flatnonzero(np.isfinite(g['c'][:,j]))
        prior[seen,j] = pd.Series(g['h'][seen,j]).shift().to_numpy()
        for h in range(9):
            clock = np.arange(h,n,9)
            target = clock+(1 if h==8 else 2)
            signal = clock[target<n]
            target = target[target<n]
            r = np.log(g['o'][target,j])-np.log(g['c'][signal,j])
            obs = pd.Series(r*r,index=target//9).dropna().rolling(63).mean()
            past = obs.reindex(np.arange(n//9)).ffill().shift().fillna(0).to_numpy()
            scale[clock,j] = 1/np.maximum(1,np.sqrt(past)/.003)
    return scale,prior


def limit(g,previous,delays):
    invalid = np.zeros_like(g['k'])
    blocked = {}
    cutoff = np.zeros(g['k'].shape[1])

    class Guard(peer70.PositionQueue):
        def observe_close(self,time,overnight):
            price = self.open[time].copy()
            for j,u in list(blocked.items()):
                if not self.state[time,j] or not self.right[time,j]:
                    blocked.pop(j)
                elif (time>=u and g['l'][time,j]>self.open[u,j]
                      and g['c'][time,j]>previous[time,j]):
                    blocked.pop(j)
                else:
                    self.open[time,j] = np.nan
            try:
                super().observe_close(time,overnight)
            finally:
                self.open[time] = price
            take = self.orders[time]>0
            cutoff[take] = g['c'][time,take]*1.003

        def rollover(self,time):
            blocked.clear()
            super().rollover(time)

        def fill_opening(self,time):
            for j in np.flatnonzero(self.buy_at==time):
                if self.open[time,j]>cutoff[j]:
                    blocked[j] = time
                    invalid[time,j] = True
                    self.buy_at[j] = -1
            super().fill_opening(time)

    x = Guard(g['o'],g['k'],g['right'],g['month'],*delays,False).run()
    return x,invalid


def split(g,x):
    w = np.zeros_like(g['o'])
    for j in range(w.shape[1]):
        buys = np.where(x['fills'][:,j]>0)[0]
        sells = np.where(x['fills'][:,j]<0)[0]
        for q,start in enumerate(buys):
            end = sells[q] if q<len(sells) else len(w)
            w[start:end,j] = .5
            t = start+1
            if (t<end and np.isfinite(g['o'][t,j]) and g['right'][t,j] and
                    g['month'][start]==g['month'][t] and g['k'][start if start%9==8 else start-1,j]):
                w[t:end,j] = 1
    return w
