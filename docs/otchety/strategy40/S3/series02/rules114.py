"""One partial sale followed by a mandatory exit. A half still occupies one seat."""
import numpy as np
from unittest.mock import patch
import author70


def plan(g):
    return {key:g['k'] & g['right'] for key in 'ABCH'}


def execute(g,key,delays,target):
    n,m = g['o'].shape
    live = {}
    paid = {}
    request = {}
    half = set()
    scheduled = {}
    path = np.zeros((n,m),bool)
    position = np.zeros((n,m),bool)
    edge = g['k'] & ~np.vstack([np.zeros((1,m),bool),g['k'][:-1]]) & g['right']
    events = edge.reshape(-1,9,m).any(1)

    class Sale(author70._Queue):
        def opening(self,i,prices,right,fills):
            for j,due in list(scheduled.items()):
                if due<=i and np.isfinite(prices[j]):
                    half.add(j)
                    del scheduled[j]
            super().opening(i,prices,right,fills)
            for j in np.nonzero(fills)[0]:
                if fills[j]>0:
                    paid[j] = i
                else:
                    live.pop(j,None)
                    half.discard(j)
                    scheduled.pop(j,None)
            position[i] = self.held
            if half:
                path[i,list(half)] = True

        def change_right(self,idx,old,new,last_state,new_month,entry,exit_,k0):
            super().change_right(idx,old,new,last_state,new_month,entry,exit_,k0)
            for j in list(live):
                if not new[j]:
                    del live[j]

        def close(self,i,valid,state,right,entry,exit_,orders):
            super().close(i,valid,state,right,entry,exit_,orders)
            for j in np.nonzero(orders)[0]:
                if orders[j]>0:
                    request[j] = i
                elif right[j]:
                    price = g['o'][paid[j],j]
                    if key=='A':
                        prices = g['l'][paid[j]:i+1,j]
                        values = prices[np.isfinite(prices)]
                        if len(values)<2 or min(values[-2:])<=price:
                            continue
                    u = request[j]
                    high = u+np.nanargmax(g['h'][u:i+1,j])
                    live[j] = i,g['l'][high,j],False,price
                    self.sell_at[j] = n+10
            for j,(start,level,trim,price) in list(live.items()):
                if not valid[j]:
                    continue
                due = i+exit_+int(i%9!=8)
                c = g['c'][i,j]
                if not trim:
                    if key in 'BH' and c>=level:
                        continue
                    trim = True
                    scheduled[j] = due
                    live[j] = start,level,trim,price
                if key=='C':
                    d = i//9-1
                    close = False
                    if d>start//9:
                        eligible = events[d] & ~position[d*9-1]
                        eligible[j] = False
                        close = eligible.any()
                elif key=='A':
                    close = g['l'][i,j]<=price
                elif key=='H':
                    close = True
                else:
                    close = c<=price
                if close:
                    self.sell_at[j] = due
                    del live[j]
    with patch.object(author70,'_Queue',Sale):
        x = author70.execute(g['o'],g['k'],g['right'],g['month'],*delays)
    x.update(price=g['o'],cash=g['div'])
    return x,x['held']-path*.5
