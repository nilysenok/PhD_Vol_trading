"""Dynamic rights based only on previously completed sessions, with independent queue replay."""
from unittest.mock import patch
import sys
import numpy as np
import live3
import paid173
from daily3 import frame,view
import author70,peer70


def run_first(d,g,core,key,lag,mod):
    base,meeting = core
    op,k = g['o'],g['k']
    valid = np.isfinite(op)&(op>0)
    owner = author70._Queue(op.shape[1])
    held = np.zeros_like(k)
    orders = np.zeros_like(k,np.int8)
    fills = np.zeros_like(orders)
    names = np.zeros_like(base)
    actions = np.zeros_like(meeting)
    why = np.zeros_like(base,np.int16)
    state = {}
    actual = key in mod.LIVE
    for i in np.flatnonzero(d['row']):
        t = i*9
        old = names[i-1]
        p = frame(d,i)
        p.day,p.meeting,p.base,p.prev = i,meeting[i],base[i],base[i-1]
        p.init = not d['row'][i-1]
        p.orders = orders[:t]
        proposal = mod.decide(d,p,key,state,old,held[:t],fills[:t],why[i])
        if proposal is not None:
            actions[i] = True
            names[i] = proposal
        else:
            names[i] = old
        if not actual:
            continue
        if (names[i]!=old).any():
            owner.change_right(t,old,names[i],k[t-1],True,*lag,False)
        for u in range(t,t+9):
            owner.opening(u,op[u],names[i],fills[u])
            held[u] = owner.held
            if u!=t:
                owner.close(u-1,valid[u-1],k[u-1],names[i],*lag,orders[u-1])
        owner.close(u,valid[u],k[u],names[i],*lag,orders[u])
    out = dict(team=names,event=actions,reasons=why)
    if actual:
        out.update(fills=fills,orders=orders,held=held)
    return out


def run_second(d,g,core,key,lag,mod):
    base,meeting = core
    right = np.zeros_like(g['k'])
    q = peer70.PositionQueue(g['o'],g['k'],right,None,*lag,False)
    flags = np.zeros_like(meeting)
    why = np.zeros_like(base,np.int16)
    held = set()
    state = {}
    actual = key in mod.LIVE
    for t in range(q.times):
        if t%9==0:
            i = t//9
            if d['row'][i]:
                p = view(d,i)
                p.init,p.meeting,p.day = not d['row'][i-1],meeting[i],i
                p.base,p.prev = (set(np.where(v)[0]) for v in (base[i],base[i-1]))
                p.orders = q.orders[:t]
                new = mod.review(d,p,key,state,held,q.held[:t],q.fills[:t],why[i])
                if new is not None:
                    held = set(new)
                    flags[i] = True
                right[t:t+9,list(held)] = True
                if actual and not np.array_equal(right[t],right[t-1]):
                    q.rollover(t)
        if actual:
            q.fill_opening(t)
            if t%9:
                q.observe_close(t-1,False)
            if t%9==8:
                q.observe_close(t,True)
    result = dict(team=right[::9],event=flags,reasons=why)
    if actual:
        result.update(orders=q.orders,held=q.held.astype(bool),fills=q.fills)
    return result



class Feed:
    def __init__(self):
        self.pause = None

    def __call__(self,n,d,g,core,key,lag):
        assert n in (186,187,188,189)
        known = g['known'].reshape(d['hour_div'].shape)
        extra = dict(hour_div=known)
        if key=='F' and n==186:
            assert self.pause is not None
            extra['previous'] = self.pause
        result = original(n,dict(d,**extra),g,core,key,lag)
        if key=='C' and lag==(1,1):
            self.pause = result['reasons'].copy()
        return result


original = live3.compare


def setup(stack):
    live3.setup(stack)
    for name,value in [('run_first',run_first),('run_second',run_second),('compare',Feed())]:
        stack.enter_context(patch.object(live3,name,value))
    stack.enter_context(patch.object(live3.flow3.r,'grid',paid173.grid))


if __name__=='__main__':
    live3.s.main(int(sys.argv[1]),sys.argv[2],setup)
