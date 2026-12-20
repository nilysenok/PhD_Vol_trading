import numpy as np
import pandas as pd
import peer70


def features(g):
    from peer142 import features as rate
    f = rate(g)
    v = pd.DataFrame(g['day']).where(g['fresh'])
    ratio = v/v.shift()
    center = ratio.median(axis=1)
    loss = (ratio.lt(center,axis=0)&ratio.ge(center,axis=0).shift(1,fill_value=False)).to_numpy()
    x = g['hh'].round(12)
    for k in 'RJC':
        marks = np.zeros_like(g['fresh'])
        rights = np.zeros_like(marks)
        owners = set()
        for d in np.flatnonzero(g['row']):
            t = d-1
            seq = [j for j in range(17) if g['fresh'][t,j] and x[t,j]>0 and np.isfinite(x[t,j])]
            seq.sort(key=lambda j:-x[t,j])
            watch = sorted(j for j in owners if (g['week'][t]!=g['week'][d] if k=='R' else loss[t,j]))
            marks[d,watch] = True
            if not g['row'][t] or (watch and k=='J'):
                owners = {j for j in seq[:3] if g['passed'][t,j]}
            else:
                test = [j for j in watch if j in seq]
                buy = [j for j in seq if j not in owners and g['passed'][t,j]]
                if test and buy:
                    old = min(test,key=lambda j:x[t,j])
                    if x[t,old]<x[t,buy[0]]:
                        owners.remove(old)
                        owners.add(buy[0])
            rights[d,list(owners)] = True
        f[k+'right'] = np.repeat(rights,9,axis=0)
        f[k+'mark'] = marks
    return f


def plan(g):
    return {k:g['k']&(g[k+'right'] if k in 'CJR' else g['right']) for k in 'HPGQJRABC'}


def execute(g,key,delays,target):
    n,m = target.shape
    events = np.zeros((n,3,m),bool)
    if key in 'CJR':
        x = peer70.execute(g['o'],target,g['right'],g['month'],*delays)
        events[::9,0] = g[key+'mark']
        change = np.diff(g['right'].astype(int),axis=0)
        events[1:,1],events[1:,2] = change>0,change<0
        return dict(x,events=events),x['held'].astype(float)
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
                    active = np.isfinite(self.open[t,[j,p]]).all()
                    sell = key in 'BG' and active and wins(t,j,p)
                    events[t,2,j] = sell
                    st[j] = not sell
            super().observe_close(t,overnight)
            self.right[t] = g['right'][t]
    x = Pair(g['o'],target.copy(),g['right'].copy(),g['month'],*delays,False).run()
    return dict(x,events=events),x['held'].astype(float)
