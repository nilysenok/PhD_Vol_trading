import pandas as pd
import numpy as np
import peer70
import s3hold


def features(g):
    f = np.zeros_like(g['k'])
    for j,s in pd.DataFrame(g['c']).items():
        s = s.dropna()
        known = (s.diff(9)>0)&(s.diff(18)>0)
        f[:,j] = known.astype(int).reindex(range(len(f))).ffill().fillna(0).to_numpy()
    return dict(support=f)


def plan(g):
    base = g['k']&g['right']
    active = np.zeros_like(base)
    for i,yes in enumerate(base):
        active[i] = (yes&np.isfinite(g['c'][i]))|(active[i-1]&g['right'][i]&(yes|g['support'][i]))
    return dict(A=active,B=base,C=base,H=base,J=base)


def execute(g,key,delays,target):
    args = (g['o'],target,g['right'],g['month'],*delays,False)
    if key=='A':
        with s3hold.queues(g)[1]:
            x = peer70.execute(*args)
        return x,x['held'].astype(float)
    if key in 'BH':
        removed = np.zeros_like(target)
        class Shift(peer70.PositionQueue):
            def rollover(self,t):
                super().rollover(t)
                self.can_cancel = np.zeros(self.assets,bool)
            def observe_close(self,t,overnight):
                old = self.sell_at.copy()
                super().observe_close(t,overnight)
                chosen = (old<0)&(self.sell_at>=0)&self.right[t]
                self.sell_at[chosen] += 2
                self.can_cancel |= chosen
                if key=='B':
                    take = self.can_cancel & (self.sell_at>t+int(not overnight)) & self.state[t]
                    take &= np.isfinite(self.open[t])&self.position
                    removed[t] = take
                    self.sell_at[take] = -1
                    self.can_cancel[take] = False
        x = Shift(*args).run()
        return dict(x,removed=removed),x['held'].astype(float)
    x = peer70.execute(*args)
    w = x['held'].astype(float)
    for j in range(w.shape[1]):
        for t in np.flatnonzero(w[:,j]):
            if x['fills'][t,j]>0:
                start = t
                when = t+1 if key=='J' else None
                w[t,j] = .5
                continue
            w[t,j] = w[t-1,j]
            last = t-2+int(t%9==0)
            if when is None:
                eligible = [u for u in range(start,min(last+1,start+3))
                            if g['support'][u,j] and np.isfinite(g['o'][u,j])]
                if eligible:
                    i = eligible[0]
                    when = i+delays[0]+(i%9!=8)
            if when==t and g['right'][t,j] and np.isfinite(g['o'][t,j]):
                if (g['month'][t]==g['month'][start] and target[start-1:last+1,j].all()
                        and -1 not in x['orders'][start-1:last+1,j]):
                    w[t,j] = 1
    return x,w
