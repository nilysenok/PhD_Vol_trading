import pandas as pd
import numpy as np
import peer70


def features(g):
    x = np.log(g['h']/g['l'])
    multi = np.zeros_like(x,bool)
    hour = np.full_like(x,-1,int)
    days = len(x)//9
    for j in range(x.shape[1]):
        t = np.isfinite(g['o'][:,j])
        y = pd.Series(x[t,j])
        multi[t,j] = (y>y.rolling(20).median().shift()).to_numpy()
        d = pd.DataFrame(x[:,j].reshape(days,9))
        h = pd.DataFrame({p:d[p].dropna().rolling(20).median().reindex(d.index).ffill().shift()
                          for p in d.columns})
        h = h.dropna()
        best = h.idxmin(axis=1).reindex(d.index).fillna(-1).to_numpy(int)
        prices = pd.Series(g['c'][t,j])
        regular = prices>prices.shift(9)*.98
        hour[t,j] = np.where(regular.to_numpy(),np.repeat(best,9)[t],-1)
    return multi,hour


def execute(g,k,events,delays):
    multi,hour = events
    part = np.zeros_like(g['k'])
    started = {}

    class Orders(peer70.PositionQueue):
        def observe_close(self,time,overnight):
            super().observe_close(time,overnight)
            if (self.orders[time]<0).any():
                for j in np.where((self.orders[time]<0)&self.right[time])[0]:
                    due = self.sell_at[j]
                    if k=='C' and hour[time,j]!=-1:
                        h = int(hour[time,j])
                        self.sell_at[j] = 9*(due//9+int(due%9>h))+h
                    if k=='A' or (k=='B' and multi[time,j]):
                        started[j] = (time,due)

        def rollover(self,time):
            super().rollover(time)
            for j in list(started):
                if not self.right[time,j]:
                    started.pop(j)

        def fill_opening(self,time):
            for j,(origin,begin) in list(started.items()):
                if time<begin:
                    continue
                p = self.open[time,j]
                if k=='B':
                    started.pop(j)
                    self.sell_at[j] = begin+1
                    part[time,j] = np.isfinite(p)
                elif time>=begin+2 or p>=g['c'][origin,j]*.997:
                    started.pop(j)
                else:
                    self.sell_at[j] += 1
            super().fill_opening(time)
            if time:
                part[time] |= part[time-1]&self.position
    result = Orders(g['o'],g['k'],g['right'],g['month'],*delays,False).run()
    return result,np.where(part,.5,result['held'].astype(float))
