"""Arm and discharge pending sales on the replay tape with separate due dates."""
import numpy as np
import peer70


def plan(g):
    base = np.logical_and(g['right'],g['k'])
    return dict(A=base,B=base,C=base,H=base)


def execute(g,key,delays,target):
    size = np.zeros(g['k'].shape)
    first = np.full(size.shape[1],-1)
    after = {}
    half = np.zeros(size.shape[1],bool)

    class Exit(peer70.PositionQueue):
        def rollover(self,t):
            super().rollover(t)
            for j in tuple(after):
                if not self.right[t,j]:
                    after.pop(j)

        def fill_opening(self,t):
            super().fill_opening(t)
            half[(first>=0)&(first<=t)&np.isfinite(self.open[t])] = True
            first[~self.position] = -1
            half[~self.position] = False
            size[t] = np.where(half,.5,self.position.astype(float))

        def observe_close(self,t,overnight):
            super().observe_close(t,overnight)
            limit = t+1 if overnight else t+2
            for j in np.where((self.orders[t]<0)&self.right[t])[0]:
                b = np.where(self.fills[:limit,j]>0)[0][-1]
                buy = np.where(self.orders[:b,j]>0)[0][-1]
                if key=='A':
                    two = np.flatnonzero(np.isfinite(self.open[b:t+1,j]))[-2:]+b
                    if len(two)!=2 or (g['l'][two,j]<=self.open[b,j]).any():
                        continue
                highest = -1
                for i in range(buy,t+1):
                    if g['h'][i,j]>highest:
                        floor = g['l'][i,j]
                        highest = g['h'][i,j]
                after[j] = t,b,floor
                self.sell_at[j] = self.times+1
            for j,(start,b,floor) in list(after.items()):
                if not np.isfinite(self.open[t,j]):
                    continue
                due = t+self.exit_delay+int(not overnight)
                if first[j]==-1 and (key in 'AC' or g['c'][t,j]<floor):
                    first[j] = due
                if first[j]==-1:
                    continue
                if key=='C':
                    a = t//9*9-9
                    if a//9<=start//9:
                        continue
                    pulse = np.any(self.state[a:a+9]&~self.state[a-1:a+8]&self.right[a:a+9],axis=0)
                    if not any(k!=j and not self.held[a-1,k] for k in np.flatnonzero(pulse)):
                        continue
                if key=='A' and g['l'][t,j]>self.open[b,j]:
                    continue
                if key=='B' and g['c'][t,j]>self.open[b,j]:
                    continue
                self.sell_at[j] = due
                del after[j]

    x = Exit(g['o'],g['k'],g['right'],g['month'],*delays,False).run()
    return x,size
