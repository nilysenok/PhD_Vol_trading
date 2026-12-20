"""One actual previous trade per name and conditional holding of a realized half."""
from unittest.mock import patch
import numpy as np
import author70
import rules129
import money


def plan(g):
    return dict.fromkeys('ABCGHJ',g['k']&g['right'])


def income(g,j,a,t,opening=False):
    ix = np.arange(a+1,t+1)
    ix = ix[np.isfinite(g['o'][ix,j])]
    credit = np.log1p(g['div'][ix,j]/g['o'][ix,j]).sum()
    return np.log(g['o' if opening else 'c'][t,j]/g['o'][a,j])+credit-.001


def run(g,key,delays,target):
    n,m = target.shape
    entered = np.full(m,-1,int)
    when = np.full(m,-1,int)
    price = np.zeros(m)
    partial = np.zeros_like(target)
    class Sale(author70._Queue):
        def opening(self,t,p,right,fills):
            super().opening(t,p,right,fills)
            entered[fills==1] = t
            entered[fills==-1] = -1
            when[fills!=0] = -1
            price[fills!=0] = 0
            reduce = self.held & (when>=0) & (t>=when) & (price==0)&np.isfinite(p)
            price[reduce] = p[reduce]
            partial[t] = price>0

        def close(self,i,valid,state,right,entry,exit_,orders):
            st = state.copy()
            for j in np.flatnonzero(self.held & valid & (entered<=i)):
                if when[j]<0 and np.round(income(g,j,entered[j],i),10)>=.02:
                    when[j] = i+exit_+int(i%9!=8)
                if key=='B' and partial[i,j] and g['c'][i,j]>1.001*price[j]:
                    st[j] = True
            super().close(i,valid,st,right,entry,exit_,orders)
    with patch.object(author70,'_Queue',Sale):
        x = author70.execute(g['o'],target,g['right'],g['month'],*delays)
    return x,x['held']-partial*.5


def execute(g,key,delays,target):
    if key in 'BH':
        return run(g,key,delays,target)
    if key in 'CJ':
        x,w = rules129.execute(g,'J',delays,target)
        if key=='J':
            return x,w
    else:
        x = author70.execute(g['o'],target,g['right'],g['month'],*delays)
        w = x['held'].astype(float)
    expected = []
    for j in range(w.shape[1]):
        first = np.where(x['fills'][:,j]>0)[0]
        ends = np.r_[np.where(x['fills'][:,j]<0)[0],len(w)]
        past = 0.
        for a,b in zip(first,ends):
            t = a+np.flatnonzero(np.isfinite(g['o'][a:b,j]))
            if key=='C':
                if b<=a+1 or w[a+1,j]<1:
                    continue
                signal = (t>a)&(g['c'][t,j]<.98*g['o'][a+1,j])
            else:
                level = np.round(past,10) if key=='A' else .01
                cash = np.r_[0,np.log1p(g['div'][t[1:],j]/g['o'][t[1:],j]).cumsum()]
                r = np.round(np.log(g['c'][t,j]/g['o'][a,j])+cash-.001,10)
                signal = (level>0)&np.r_[False,(r[:-1]>=level)&(r[1:]<level)]
            cut = b
            if signal.any():
                mark = t[np.argmax(signal)]
                pos = t.searchsorted(mark+delays[1]+int(mark%9!=8))
                if pos<len(t):
                    cut = t[pos]
                    w[cut:b,j] = .5
            if b<len(w) and key=='A':
                past = (income(g,j,a,b,True)+income(g,j,a,cut,True))*.5
                expected.append(past*100/3)
    if key=='A':
        trades,_ = money.ledger(g,w,x)
        np.testing.assert_allclose(trades[trades[:,4]==0,3],expected,atol=1e-10,rtol=0)
    return x,w
