"""Credit only prior holders in the currently open episode, from that close onward."""
from unittest.mock import patch
import author70
import numpy as np


def plan(g):
    return dict.fromkeys('ABCHG',g['k']&g['right'])


def execute(g,key,delays,target):
    n,m = target.shape
    entered = np.full(m,-1,int)
    amount = np.zeros(m)
    used = np.zeros_like(g['c'])
    first = np.full(m,-20,int)
    class Account(author70._Queue):
        def opening(self,t,price,right,fills):
            super().opening(t,price,right,fills)
            entered[fills==1] = t
            entered[fills==-1] = -1
            amount[fills!=0] = 0

        def close(self,i,valid,state,right,entry,exit_,orders):
            live = self.held & valid & (entered<=i)
            target = state.copy()
            if key=='C':
                first[g['known'][i]>0] = i
                clears = valid & (i>first) & (g['c'][i]>g['h'][first.clip(min=0),np.arange(m)])
                first[clears] = -20
                target[(i-first<=8)&~self.held] = False
            else:
                if key in 'AB':
                    eligible = live & (entered<i)
                    amount[eligible] += g['known'][i,eligible]
                    used[i,eligible] = g['known'][i,eligible]
                p = g['o'][entered,np.arange(m)]
                if key in 'AH':
                    target[live & (g['c'][i]+amount<.97*p)] = False
                else:
                    target[live & (g['c'][i]+amount>=1.001*p)] = True
            super().close(i,valid,target,right,entry,exit_,orders)
    with patch.object(author70,'_Queue',Account):
        x = author70.execute(g['o'],target,g['right'],g['month'],*delays)
    return dict(x,used=used,known=g['known'],paid=g['div']),x['held'].astype(float)
