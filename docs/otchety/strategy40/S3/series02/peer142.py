import numpy as np
import pandas as pd
import peer70


def features(g):
    prices = pd.DataFrame(g['c'])
    out = {}
    for j in prices:
        s = prices[j].dropna()
        out[j] = (s/s.shift(9)).reindex(prices.index).ffill().fillna(-np.inf)
    return dict(relative=pd.DataFrame(out).to_numpy())


def plan(g):
    return {k:g['right']&g['k'] for k in 'HJAGBC'}


def position(g,i,j):
    values = g['relative'][i]
    order = (values>values[j])|((values==values[j])&(np.arange(len(values))<j))
    return np.sum(order&g['right'][i])


def execute(g,key,delays,target):
    n,m = target.shape
    events = np.zeros((n,2,m),bool)
    blocked = {}
    class Limit(peer70.PositionQueue):
        def rollover(self,t):
            if t:
                old,new = self.right[t-1],self.right[t]
                if key in 'CJ':
                    blocked.clear()
                    contenders = set(np.where(new & ~old)[0])
                for j in range(m):
                    if key in 'AH' and old[j]!=new[j] and g['k'][t-1,j]:
                        if old[j] or key=='H':
                            blocked[j] = None
                            events[t,0,j] = True
                    if key in 'BG' and not new[j]:
                        blocked.pop(j,None)
                    if key in 'CJ' and new[j] and self.buy_at[j]>=0:
                        events[t,0,j] = True
                        blocked[j] = contenders
            super().rollover(t)

        def fill_opening(self,t):
            wanted = np.flatnonzero(self.buy_at==t)
            super().fill_opening(t)
            if key in 'BG':
                for j in wanted:
                    if self.right[t,j] and not self.position[j] and np.isfinite(self.open[t,j]):
                        observed = t-2+int(t%9==0)
                        blocked[j] = position(g,observed,j)
                        events[t,0,j] = True

        def observe_close(self,t,overnight):
            st = self.state[t].copy()
            for j,limit in list(blocked.items()):
                if not g['k'][t,j]:
                    del blocked[j]
                    continue
                if not st[j] or self.position[j] or not np.isfinite(self.open[t,j]):
                    continue
                if (key=='B' and position(g,t,j)<limit) or (
                    key=='C' and not any(g['k'][t,p] for p in limit)):
                    del blocked[j]
                    continue
                events[t,1,j] = True
                self.state[t,j] = False
            super().observe_close(t,overnight)
            self.state[t] = st
    x = Limit(g['o'],target.copy(),g['right'],g['month'],*delays,False).run()
    return dict(x,events=events),x['held'].astype(float)
