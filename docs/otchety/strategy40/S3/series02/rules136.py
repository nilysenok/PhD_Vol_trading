"""Online sign counters and actual age since entry."""
from unittest.mock import patch
import numpy as np
import author70


def plan(g):
    return dict.fromkeys('ABCHGJ',g['k']&g['right'])


def execute(g,key,delays,target):
    n,m = target.shape
    counts,credit,down,up,off = [np.zeros(m) for _ in range(5)]
    start = np.zeros(m,int)
    values = {}
    locked = np.zeros(m,bool)
    sell = np.full(m,-1,int)
    part = np.zeros_like(target)
    class Age(author70._Queue):
        def opening(self,t,p,right,fills):
            super().opening(t,p,right,fills)
            for j in np.flatnonzero(fills>0):
                start[j] = t
                values[j] = []
                for item in (counts,credit,down,up,off):
                    item[j] = 0
                sell[j] = -1
            if t:
                part[t] = self.held & (part[t-1]|((sell>=0)&(sell<=t)&np.isfinite(p)))

        def close(self,i,valid,state,right,entry,exit_,orders):
            st = state.copy()
            locked[~state] = False
            for j in np.flatnonzero(valid&self.held&(start<=i)):
                if start[j]<i:
                    credit[j] += np.log1p(g['div'][i,j]/g['o'][i,j])
                gain = np.round(np.log(g['c'][i,j]/g['o'][start[j],j])+credit[j]-.001,10)
                row = values[j]
                row.append(np.sign(gain))
                counts[j] += np.sign(gain)
                age = len(row)
                if key in 'AH' and age>=18 and state[j]:
                    if key=='H' or (counts[j]<0 and next(v for v in row if v)!=-1):
                        locked[j] = True
                if key in 'BG' and age>=27 and age%9==0 and sell[j]<0:
                    a,b,c = (np.array(row[-27:]).reshape(3,9)>0).sum(1)
                    if key=='G' or a>b>c:
                        sell[j] = i+exit_+(i%9!=8)
                if key in 'CJ':
                    if gain>0:
                        up[j] += 1
                    else:
                        down[j] = 1 if up[j] else down[j]+1
                        up[j] = 0
                    off[j] = 0 if state[j] else off[j]+1
                    if age>=27 and not state[j]:
                        st[j] = (up[j]>down[j]>0 if key=='C' else off[j]<=9)
            st[locked] = False
            super().close(i,valid,st,right,entry,exit_,orders)
    with patch.object(author70,'_Queue',Age):
        x = author70.execute(g['o'],target,g['right'],g['month'],*delays)
    return x,x['held']-part*.5
