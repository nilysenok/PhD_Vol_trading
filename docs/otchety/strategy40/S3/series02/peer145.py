import numpy as np
import pandas as pd
import peer70


def features(g):
    n,m = g['o'].shape
    broken,friction = [],[]
    for j in range(m):
        c = pd.Series(g['c'][:,j]).dropna()
        b = c<c.shift(9)
        beginning = b&~b.shift(1,fill_value=False)
        active = pd.Series(c.index,index=c.index).where(beginning).ffill().where(b,n)
        prices = abs(pd.Series(g['o'][:,j])[c.index]/c-1)
        w = (prices.rolling(9).apply(np.mean,raw=True)+.001).round(12)
        friction.append(w.reindex(range(n)).ffill())
        broken.append(active.reindex(range(n)).ffill().fillna(n))
    return dict(broken=np.array(broken,int).T,friction=np.array(friction).T)


def plan(g):
    return {k:g['k']&g['right'] for k in 'HGJABC'}


def execute(g,key,delays,target):
    n,m = target.shape
    events = np.zeros((n,3,m),bool)
    class Swap(peer70.PositionQueue):
        def rollover(self,t):
            self.wait = set()
            self.bought = None
            self.pool = set()
            if not t:
                return super().rollover(t)
            old,new = set(np.where(self.right[t-1])[0]),set(np.where(self.right[t])[0])
            group = [j for j in sorted(old-new) if self.position[j] and
                     g['k'][t-1,j] and self.sell_at[j]<0]
            prev = self.sell_at.copy()
            super().rollover(t)
            if len(group)>1 and len(new-old)>1 and key!='H':
                events[t,0,group] = True
                if key in 'CJ':
                    s = g['friction'][t-1]
                    if all(np.isfinite(s[j]) for j in group):
                        chosen = (min if key=='C' else max)(group,key=lambda j:s[j])
                        self.wait.add(chosen)
                else:
                    if key=='A':
                        group.sort(key=lambda j:g['broken'][t-1,j])
                    self.wait.update(group[1:])
                    if key=='B':
                        self.pool = new-old
                for j in self.wait:
                    self.sell_at[j] = prev[j]
                    events[t,1,j] = True

        def fill_opening(self,t):
            wanted = np.flatnonzero(self.buy_at==t)
            super().fill_opening(t)
            for j in wanted:
                if self.fills[t,j] and j in self.pool:
                    self.bought = t
                elif self.right[t,j] and np.isfinite(self.open[t,j]) and not self.position[j]:
                    events[t,2,j] = True
            self.wait.difference_update(np.flatnonzero(self.fills[t]<0))

        def observe_close(self,t,overnight):
            st = self.state[t]
            if self.pool and self.bought is not None and self.bought<=t:
                self.pool.clear()
            allowed = self.bought is None and not any(self.buy_at[j]>=0 and st[j] for j in self.pool)
            for j in sorted(self.pool):
                if not st[j] or self.position[j] or self.buy_at[j]>=0:
                    continue
                if not allowed:
                    st[j] = False
                elif np.isfinite(self.open[t,j]):
                    allowed = False
            if self.pool or key in ('C','J'):
                for j in self.wait:
                    if g['k'][t,j]:
                        self.right[t,j] = st[j] = True
            super().observe_close(t,overnight)
            self.right[t] = g['right'][t]
    x = Swap(g['o'],target.copy(),g['right'].copy(),g['month'],*delays,False).run()
    return dict(x,events=events),x['held'].astype(float)
