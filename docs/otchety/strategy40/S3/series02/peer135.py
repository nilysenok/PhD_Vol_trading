import numpy as np
import peer70
import peer129


def plan(g):
    return {key:g['right']&g['k'] for key in 'JHGABC'}


def partial(g,key,delays,target):
    w = np.zeros_like(g['o'])
    class Hold(peer70.PositionQueue):
        def fill_opening(self,t):
            super().fill_opening(t)
            for j in np.flatnonzero(self.position):
                if self.fills[t,j]>0:
                    start[j] = t
                    planned[j] = None
                if planned[j] is None or t<planned[j]:
                    w[t,j] = 1.
                elif np.isfinite(self.open[t,j]):
                    if w[t-1,j]!=.5:
                        sale[j] = t
                    w[t,j] = .5
                else:
                    w[t,j] = w[t-1,j]

        def observe_close(self,t,overnight):
            st = self.state[t].copy()
            for j in np.flatnonzero(self.position & np.isfinite(self.open[t])):
                a = start[j]
                if a>t:
                    continue
                if planned[j] is None:
                    d = slice(a+1,t+1)
                    paid = np.log1p(g['div'][d,j]/self.open[d,j])
                    gain = np.log(g['c'][t,j]/self.open[a,j])+np.nansum(paid)-.001
                    if round(float(gain),10)>=.02:
                        planned[j] = t+delays[1]+int(not overnight)
                if key=='B' and w[t,j]==.5 and g['c'][t,j]>self.open[sale[j],j]*1.001:
                    self.state[t,j] = True
            super().observe_close(t,overnight)
            self.state[t] = st
    sale,start,planned = {},{},{}
    x = Hold(g['o'],target.copy(),g['right'],g['month'],*delays,False).run()
    return x,w


def execute(g,key,delays,target):
    if key in 'BH':
        return partial(g,key,delays,target)
    if key in 'CJ':
        x,w = peer129.execute(g,'J',delays,target)
        if key=='J':
            return x,w
    else:
        x = peer70.execute(g['o'],target,g['right'],g['month'],*delays)
        w = x['held'].astype(float)
    for j in range(w.shape[1]):
        last = 0.
        for t in np.flatnonzero(x['held'][:,j]|(x['fills'][:,j]<0)):
            if x['fills'][t,j]>0:
                reduced,above = False,False
                base = g['o'][t,j]
                when = second = None
                value,credit = 0.,0.
                level = last if key=='A' else .01
            elif np.isfinite(g['o'][t,j]):
                credit += np.log1p(g['div'][t,j]/g['o'][t,j])
            if x['fills'][t,j]<0:
                cash = np.log(g['o'][t,j]/base)+credit-.001
                last = round(float((cash+value)/2 if reduced else cash),10)
                continue
            if when is not None and when<=t and np.isfinite(g['o'][t,j]) and not reduced:
                value = np.log(g['o'][t,j]/base)+credit-.001
                reduced = True
            if reduced:
                w[t,j] = .5
            if np.isnan(g['o'][t,j]) or when is not None:
                continue
            if key=='C':
                if w[t,j]==1 and second is None:
                    second = g['o'][t,j]
                trigger = second is not None and g['c'][t,j]<second*.98
            else:
                current = round(float(np.log(g['c'][t,j]/base)+credit-.001),10)
                trigger = level>0 and above and current<level
                above = current>=level
            if trigger:
                when = t+delays[1]+(t%9!=8)
    return x,w
