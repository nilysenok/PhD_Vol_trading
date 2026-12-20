from unittest.mock import patch
import peer137 as previous_rule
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


def position(g,i,j):
    values = g['relative'][max(0,i-i%9-1)]
    order = (values>values[j])|((values==values[j])&(np.arange(len(values))<j))
    return np.sum(order&g['right'][i])


def other(g,key,delays,target):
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
                        observed = t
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
                    key=='C' and not any(g['k'][max(0,t-t%9-1),p] for p in limit)):
                    del blocked[j]
                    continue
                events[t,1,j] = True
                self.state[t,j] = False
            super().observe_close(t,overnight)
            self.state[t] = st
    x = Limit(g['o'],target.copy(),g['right'],g['month'],*delays,False).run()
    return dict(x,events=events),x['held'].astype(float)

def links(g,x,key):
    months,inv = np.unique(g['month'],return_inverse=True)
    t = np.where(np.r_[True,np.diff(inv)!=0])[0]
    points = g['right'][t[1:]].astype(int)-g['right'][t[1:]-1].astype(int)
    maps = []
    for z in points:
        maps.append(dict(zip(np.where(z>0)[0],np.where(z<0)[0])))
    wait = np.zeros_like(g['k'])
    notes = np.zeros((len(wait),3),int)
    for k in range(1,len(maps)):
        begin,mid = t[k:k+2]
        stop = t[k+2] if k+2<len(t) else len(wait)
        for i,j in maps[k].items():
            if maps[k-1].get(j)!=i:
                continue
            notes[mid,0] += 1
            a = x['fills'][begin:mid,i]
            b = x['fills'][begin:mid,j]
            if -1 not in a or 1 not in b or a.argmin()>=b.argmax():
                continue
            notes[mid,1] += 1
            price = g['o'][begin+a.argmin(),i]
            start = begin+b.argmax()
            after = x['fills'][start:stop,j]
            if -1 in after:
                end = start+after.argmin()
                value = previous_rule.realized(g,j,start,end)
                if value<0:
                    allowed = max(mid,end+9-end%9)
                    if allowed>=stop:
                        continue
                    notes[allowed,2] += 1
                    for time in range(allowed,stop):
                        wait[time,i] = key=='G' or np.log(g['c'][time,i]/price)<-value
    return wait,notes



def plan(g):
    return {k:g['k']&g['right'] for k in 'ABCHGJ'}


def execute(g,key,delays,target):
    if key in 'AH':
        with patch.object(previous_rule,'links',links):
            return previous_rule.execute(g,dict(A='B',H='G')[key],delays,target)
    return other(g,key,delays,target)
