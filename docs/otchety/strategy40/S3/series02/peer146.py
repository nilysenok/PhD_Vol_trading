import numpy as np
import pandas as pd
import peer70


def features(g):
    n,m = g['c'].shape
    out = {k:np.zeros((n,m),bool) for k in ('low','high','local','daily')}
    for j in range(m):
        c = pd.Series(g['c'][:,j]).dropna()
        window = c.shift(1).rolling(9)
        out['low'][c.index,j] = c<window.min()
        out['high'][c.index,j] = c>window.max()
        prev = None
        local = daily = False
        for t in range(n):
            if out['low'][t,j]:
                local = True
            if out['high'][t,j]:
                local = False
            if t%9==8:
                low = np.min(g['l'][t-8:t+1,j])
                if np.isfinite(low):
                    daily = prev is not None and g['c'][t,j]<prev
                    prev = low
            out['daily'][t,j],out['local'][t,j] = daily,local
    return out


def plan(g):
    return {k:g['k']&g['right'] for k in 'HPGQJRABC'}


def execute(g,key,delays,target):
    n,m = target.shape
    events = np.zeros((n,3,m),bool)
    w = np.zeros_like(target,float)
    entries = {}
    class Rule(peer70.PositionQueue):
        link = None
        def rollover(self,t):
            self.link = None
            if t and key not in 'AHP':
                out,inc = [],[]
                for j in range(m):
                    if not g['k'][t-1,j] and self.right[t-1,j]:
                        continue
                    if self.right[t-1,j] and not self.right[t,j]:
                        if self.position[j] and self.sell_at[j]<0:
                            out.append(j)
                    elif self.right[t,j] and not self.right[t-1,j] and not self.position[j] and g['k'][t-1,j]:
                        inc.append(j)
                    if self.position[j] and not self.right[t-1,j] and self.sell_at[j]<0:
                        self.sell_at[j] = t+self.exit_delay-1
                pos = int(key in 'CJR')
                if inc and pos<len(out):
                    j = out[pos]
                    self.link = (j,inc[0],t+self.exit_delay-1)
                    events[t,0,j] = True
            super().rollover(t)
            if self.link and key!='Q':
                self.sell_at[self.link[0]] = -1

        def fill_opening(self,t):
            super().fill_opening(t)
            w[t] = self.position
            if t:
                w[t,(w[t-1]==.5)&self.position] = .5
            for j in np.flatnonzero(self.fills[t]):
                if self.position[j]:
                    entries[j] = t
                else:
                    entries.pop(j,None)
            if self.link and key in 'CJR':
                j,p,when = self.link
                if self.position[j] and t>=when and (np.isfinite(self.open[t,j]) or w[t-1,j]==.5):
                    w[t,j] = .5

        def observe_close(self,t,overnight):
            st = self.state[t]
            if key in 'AP':
                st[g['daily'][t]] = False
            if key in 'AH':
                st[g['local'][t]&~self.position] = False
                self.buy_at[~st] = -1
            if self.link:
                j,p,_ = self.link
                if key in 'GBQ' and (self.position[j] or self.held[t,j]
                                       or (key!='G' and not g['high'][t,p])):
                    st[p] = False
                if j in entries and key!='Q':
                    self.right[t,j] = True
                    st[j] = g['k'][t,j]
                    if key in 'CJR' and st[j] and self.sell_at[j]<0 and np.isfinite(self.open[t,j]):
                        loss = p in entries and entries[p]<=t and st[p] and g['c'][t,p]<self.open[entries[p],p]
                        if dict(C=loss and g['low'][t,j],R=loss,J=g['low'][t,j])[key]:
                            events[t,2,j] = True
                            st[j] = False
            super().observe_close(t,overnight)
            self.right[t] = g['right'][t]
            if self.link and self.orders[t,p]==1:
                events[t,1,p] = True
                if key in 'GBQ':
                    self.link = None
    x = Rule(g['o'],target.copy(),g['right'].copy(),g['month'],*delays,False).run()
    return dict(x,events=events),w
