from unittest.mock import patch
import numpy as np
import peer70
from peer142 import features as pace
from peer146 import features as cover


def features(g):
    return dict(pace(g),**cover(g))


def plan(g):
    return {k:g['k']&g['right'] for k in 'ABCHGDJE'}


def execute(g,key,delays,target):
    q = dict(A=(batch,'B'),H=(batch,'G'),B=(remaining,'C'),G=(remaining,'J'),D=(remaining,'R'),
             C=(contest,'B'),J=(contest,'G'),E=(contest,'Q'))
    fn,k = q[key]
    return fn(g,k,delays,target)


def batch(g,key,delays,target):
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
            if self.pool and self.bought is not None and self.bought//9<t//9:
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


def remaining(g,key,delays,target):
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
                        end = t-t%9
                        purchases = np.where(self.fills[:end,p]>0)[0]
                        loss = (end>0 and self.held[end-1,p] and g['k'][end-1,p] and
                                g['c'][end-1,p]<self.open[purchases[-1],p])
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


def contest(g,key,delays,target):
    n,m = target.shape
    events = np.zeros((n,3,m),bool)
    obs = np.cumsum(np.isfinite(g['o']),axis=0)
    cost = {}
    stopped = set()
    run = set()
    def wins(t,a,b):
        old,new = g['relative'][t,[a,b]]
        return (np.isfinite(old+new) and g['k'][t,b]
                and new>old*(1 if key=='G' else 1.001))
    class Pair(peer70.PositionQueue):
        link = None
        def rollover(self,t):
            self.link = None
            if t and key in 'BGQ':
                old,new = self.right[t-1],self.right[t]
                gone,added = [],[]
                for j in range(m):
                    if self.position[j] and not old[j] and self.sell_at[j]<0:
                        self.sell_at[j] = t+self.exit_delay-1
                    if not g['k'][t-1,j]:
                        continue
                    if old[j] and not new[j] and j in cost and self.sell_at[j]<0:
                        gone.append(j)
                    if new[j] and not old[j] and j not in cost:
                        added.append(j)
                if gone and added:
                    a,b = gone[0],added[0]
                    self.link = (a,b)
                    events[t,0,a] = True
                    events[t,1,a] = not wins(t-1,a,b)
            super().rollover(t)
            if self.link and events[t,1,self.link[0]]:
                self.sell_at[self.link[0]] = -1

        def fill_opening(self,t):
            super().fill_opening(t)
            for j in np.flatnonzero(self.fills[t]):
                if self.position[j]:
                    cost[j] = t
                else:
                    cost.pop(j)
                    run.discard(j)

        def observe_close(self,t,overnight):
            st = self.state[t]
            for j in list(stopped):
                if not g['k'][t,j]:
                    stopped.remove(j)
                elif j not in cost:
                    st[j] = False
            if key in 'AHP':
                for j,born in cost.items():
                    if born>t or not self.right[t,j] or self.sell_at[j]>=0 or not np.isfinite(self.open[t,j]):
                        continue
                    age = obs[t,j]-obs[born,j]+1
                    above = g['c'][t,j]>self.open[born,j]
                    if age==9:
                        events[t,0,j] = True
                    if age==9 and key in 'AH' and not above:
                        events[t,1,j] = True
                        st[j] = False
                    elif age>=9 and key in 'AP':
                        if not st[j]:
                            run.add(j)
                        if j in run:
                            st[j] = events[t,2,j] = above
                    if not st[j] and g['k'][t,j]:
                        stopped.add(j)
            elif self.link:
                j,p = self.link
                if j in cost or self.held[t,j]:
                    st[p] = False
                if j in cost and self.sell_at[j]<0 and g['k'][t,j]:
                    self.right[t,j] = True
                    end = t-t%9
                    active = end and np.isfinite(self.open[t,j]) and np.isfinite(self.open[end-1,[p,j]]).all()
                    sell = key in 'BG' and active and wins(end-1,j,p)
                    events[t,2,j] = sell
                    st[j] = not sell
            super().observe_close(t,overnight)
            self.right[t] = g['right'][t]
    x = Pair(g['o'],target.copy(),g['right'].copy(),g['month'],*delays,False).run()
    return dict(x,events=events),x['held'].astype(float)


