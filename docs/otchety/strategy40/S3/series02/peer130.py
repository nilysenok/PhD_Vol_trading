import numpy as np
import peer70


def plan(g):
    return {key:np.logical_and(g['right'],g['k']) for key in 'ABCHG'}


def execute(g,key,delays,target):
    used = np.zeros_like(g['o'])
    blocked = np.zeros_like(target)
    if key=='C':
        for j in range(len(target.T)):
            for event in np.flatnonzero(g['known'][:,j]>0):
                for i in range(event,min(event+9,len(target))):
                    if i>event and (g['known'][i,j]>0 or g['c'][i,j]>g['h'][event,j]):
                        break
                    blocked[i,j] = True
    class Holdings(peer70.PositionQueue):
        def observe_close(self,t,overnight):
            old = self.state[t].copy()
            if key=='C':
                self.state[t] &= self.position|~blocked[t]
            else:
                for j in np.flatnonzero(self.position & np.isfinite(self.open[t])):
                    # Position includes a possible coincident open, which has no completed close yet.
                    at = np.flatnonzero(self.fills[:,j]>0)[-1]
                    if at>t:
                        continue
                    mark = g['c'][t,j]
                    if key in 'AB' and at<t:
                        used[t,j] = g['known'][t,j]
                        mark += g['known'][at+1:t+1,j].sum()
                    if key in 'AH':
                        self.state[t,j] &= mark>=self.open[at,j]*.97
                    elif mark>=self.open[at,j]*1.001:
                        self.state[t,j] = True
            super().observe_close(t,overnight)
            self.state[t] = old
    x = Holdings(g['o'],target.copy(),g['right'],g['month'],*delays,False).run()
    return dict(x,used=used,known=g['known'],paid=g['div']),x['held'].astype(float)
