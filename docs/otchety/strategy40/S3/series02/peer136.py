import numpy as np
import peer70


def plan(g):
    return {key:np.logical_and(g['right'],g['k']) for key in 'HGJABC'}


def execute(g,key,delays,target):
    stop = np.full(len(target.T),-1,int)
    barred = set()
    changed = np.zeros_like(target)
    class Count(peer70.PositionQueue):
        def fill_opening(self,t):
            super().fill_opening(t)
            stop[self.fills[t]!=0] = -1
            changed[t] = (self.position & (stop>=0) & (stop<=t)
                          & (np.isfinite(self.open[t])|changed[t-1]))

        def observe_close(self,t,overnight):
            st = self.state[t].copy()
            for j in list(barred):
                if not st[j]:
                    barred.remove(j)
            for j in np.flatnonzero(self.position&np.isfinite(self.open[t])):
                first = np.flatnonzero(self.fills[:,j]>0)[-1]
                use = np.flatnonzero(np.isfinite(self.open[first:t+1,j]))+first
                length = len(use)
                if length<(18 if key in 'AH' else 27):
                    continue
                op = self.open[use,j]
                cash = np.r_[0,np.log1p(g['div'][use[1:],j]/op[1:]).cumsum()]
                r = np.round(np.log(g['c'][use,j]/op[0])+cash-.001,10)
                if key in 'AH' and st[j]:
                    yes,no = np.where(r>0)[0],np.where(r<0)[0]
                    if key=='H' or (0<len(yes)<len(no) and yes[0]<no[0]):
                        barred.add(j)
                if key in 'BG' and length%9==0 and stop[j]<0:
                    counts = [np.sum(r[v:v+9]>0) for v in range(length-27,length,9)]
                    if key=='G' or np.all(np.diff(counts)<0):
                        stop[j] = t+self.exit_delay+int(not overnight)
                if key=='C' and not st[j] and r[-1]>0:
                    before = np.flatnonzero(r<=0)
                    if before.size:
                        prev = np.flatnonzero(r[:before[-1]]>0)
                        size = before[-1]-(prev[-1] if prev.size else -1)
                        self.state[t,j] = length-1-before[-1]>size
                if key=='J' and not st[j]:
                    self.state[t,j] = self.state[use[-10:],j].any()
            self.state[t,list(barred)] = False
            super().observe_close(t,overnight)
            self.state[t] = st
    x = Count(g['o'],target.copy(),g['right'],g['month'],*delays,False).run()
    return x,x['held'].astype(float)-.5*changed
