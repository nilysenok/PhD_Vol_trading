import numpy as np
import pandas as pd
import peer70


def features(g):
    frame = pd.DataFrame(g['c'])
    def transform(f):
        return frame.apply(lambda y:f(y.dropna()).reindex(y.index)).to_numpy()
    return dict(fall=frame.to_numpy()<transform(lambda y:y.shift(9)),
                safe=frame.to_numpy()>transform(lambda y:y.shift().rolling(9).min()),
                peak=np.nan_to_num(transform(lambda y:y.rolling(9).max()),nan=np.inf))


def plan(g):
    return {k:g['right']&g['k'] for k in 'HGABC'}


def execute(g,key,delays,target):
    block = set()
    links = {}
    sell_half = {}
    w = np.zeros_like(target,float)
    record = np.zeros((len(w),3,w.shape[1]),np.int16)
    class Switch(peer70.PositionQueue):
        def fill_opening(self,t):
            super().fill_opening(t)
            w[t] = self.position
            for j in np.flatnonzero(self.fills[t]):
                sell_half.pop(j,None)
                links.pop(j,None)
            for j,h in sell_half.items():
                if t>=h and (np.isfinite(self.open[t,j]) or w[t-1,j]==.5):
                    w[t,j] = .5

        def observe_close(self,t,overnight):
            st = self.state[t]
            self.buy_at[~st] = -1
            for j in list(block):
                if not g['k'][t,j]:
                    block.remove(j)
                elif not self.position[j]:
                    st[j] = False
            last = t-t%9-1
            reduce = None
            previous = {}
            if last>=8 and self.month[t]==self.month[last]:
                for a,p in zip(*np.where(self.orders[last-8:last+1]>0)):
                    if self.right[t,p] and g['k'][last,p]:
                        previous[p] = last-8+a
            for j in np.flatnonzero(g['fall'][t]&st&self.held[t].astype(bool)):
                if not self.position[j] or j in sell_half or self.sell_at[j]>=0:
                    continue
                other = min((p for p in previous if p!=j),default=-1)
                if key in 'HG' or other>=0:
                    reduce = j
                    break
            for j,(other,mark) in list(links.items()):
                if not st[j]:
                    del links[j]
                elif np.isfinite(self.open[t,j]):
                    if key=='C' and not g['k'][last,other] and g['safe'][t,j]:
                        self.sell_at[j] = -1
                        block.discard(j)
                        del links[j]
                        record[t,2,j] = 1
                    elif (key=='B' and w[last,j]==.5 and self.held[last,other]
                          and target[last,other] and g['c'][last,other]>=mark and self.sell_at[j]<0):
                        st[j] = False
                        block.add(j)
                        del links[j]
                        record[t,1,j] = 1
            if reduce is not None:
                j = reduce
                other = min(p for p in previous if p!=j) if key in 'ABC' else -1
                record[t,0,j] = other+2
                if key=='B' or key=='C':
                    links[j] = other,g['peak'][previous[other],other]
                if key in ('A','H','C'):
                    st[j] = False
                    block.add(j)
                else:
                    sell_half[j] = t+self.exit_delay+int(not overnight)
            super().observe_close(t,overnight)
    x = Switch(g['o'],target.copy(),g['right'],g['month'],*delays,False).run()
    return dict(x,events=record),w
