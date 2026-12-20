"""Dynamic rights based only on previously completed sessions, with independent queue replay."""
import importlib
from unittest.mock import patch
import sys
import numpy as np
import flow4
import flow3
import dev4
import gate4
from gate189 import restrict
from flow3 import dated148,s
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
    denied = np.zeros_like(g["k"])
    expired=np.zeros_like(denied)
    rolled=np.zeros_like(denied)
    actual = key in mod.LIVE
    for i in np.flatnonzero(d['row']):
        t = i*9
        old = names[i-1]
        p = frame(d,i)
        p.day,p.meeting,p.base,p.prev = i,meeting[i],base[i],base[i-1]
        p.init = not d['row'][i-1]
        p.denied = denied[:t]
        p.pending=owner.buy_at>=t
        p.expired=expired[:t]
        p.orders=orders[:t]
        proposal = mod.decide(d,p,key,state,old,held[:t],fills[:t],why[i])
        if proposal is not None:
            actions[i] = True
            names[i] = proposal
        else:
            names[i] = old
        if not actual:
            continue
        if (names[i]!=old).any():
            rolled[t]=p.pending
            owner.change_right(t,old,names[i],k[t-1],True,*lag,False)
        for u in range(t,t+9):
            expired[u]=(owner.buy_at==u)&~valid[u]
            waiting = (owner.buy_at==u)&valid[u]&names[i]&~owner.held&(owner.sell_at<0)
            owner.opening(u,op[u],names[i],fills[u])
            denied[u] = waiting&(fills[u]!=1)
            if denied[u].any():
                assert owner.held.sum()==3
            held[u] = owner.held
            if u!=t:
                owner.close(u-1,valid[u-1],k[u-1],names[i],*lag,orders[u-1])
        owner.close(u,valid[u],k[u],names[i],*lag,orders[u])
    out = dict(team=names,event=actions,reasons=why)
    if actual:
        out.update(fills=fills,orders=orders,held=held,denied=denied,expired=expired,rolled=rolled)
    return out


def run_second(d,g,core,key,lag,mod):
    base,meeting = core
    right = np.zeros_like(g['k'])
    q = peer70.PositionQueue(g['o'],g['k'],right,None,*lag,False)
    flags = np.zeros_like(meeting)
    why = np.zeros_like(base,np.int16)
    held = set()
    state = {}
    denied = np.zeros_like(g["k"])
    expired=np.zeros_like(denied)
    rolled=np.zeros_like(denied)
    actual = key in mod.LIVE
    for t in range(q.times):
        if t%9==0:
            i = t//9
            if d['row'][i]:
                p = view(d,i)
                p.init,p.meeting,p.day = not d['row'][i-1],meeting[i],i
                p.base,p.prev = (set(np.where(v)[0]) for v in (base[i],base[i-1]))
                p.denied = denied[:t]
                p.pending=set(np.flatnonzero(q.buy_at!=-1))
                p.expired=expired[:t]
                p.orders=q.orders[:t]
                new = mod.review(d,p,key,state,held,q.held[:t],q.fills[:t],why[i])
                if new is not None:
                    held = set(new)
                    flags[i] = True
                right[t:t+9,list(held)] = True
                if actual and not np.array_equal(right[t],right[t-1]):
                    due_before=q.buy_at.copy()
                    q.rollover(t)
                    rolled[t]=(q.buy_at!=due_before)
        if actual:
            due = np.flatnonzero(q.buy_at==t)
            q.fill_opening(t)
            for j in due:
                if not np.isfinite(q.open[t,j]):
                    expired[t,j]=True
                if q.right[t,j] and np.isfinite(q.open[t,j]) and not q.position[j]:
                    assert q.position.sum()==3
                    denied[t,j] = True
            if t%9:
                q.observe_close(t-1,False)
            if t%9==8:
                q.observe_close(t,True)
    result = dict(team=right[::9],event=flags,reasons=why)
    if actual:
        result.update(orders=q.orders,held=q.held.astype(bool),fills=q.fills,denied=denied,expired=expired,rolled=rolled)
    return result


def compare(n,d,g,core,key,lag):
    assert not ((g['k'][1:]!=g['k'][:-1])&~np.isfinite(g['o'][1:])).any()
    modules = [importlib.import_module(tag+str(n)) for tag in ('rules','peer')]
    assert modules[0].LIVE==modules[1].LIVE
    block=~core[0].repeat(9,axis=0)
    with restrict(block):
        a = run_first(d,g,core,key,lag,modules[0])
        b = run_second(d,g,core,key,lag,modules[1])
    assert not (a['fills'][block]>0).any() and not (a['orders'][block]>0).any()
    assert a.keys()==b.keys()
    for k in a:
        np.testing.assert_array_equal(a[k],b[k],err_msg=key+k)
    team = a['team']
    assert team.sum(1).max()<=3 and not team[~d['row']].any()
    assert not ((team[1:]!=team[:-1]).any(1)&~a['event'][1:]).any()
    return a


def setup(stack):
    flow3.setup(stack)
    stack.enter_context(patch.object(s.series,"calc",dev4.calc))
    cache = {}
    def rank(n,f,g):
        days = f.ds.to_numpy(dtype='datetime64[D]').astype(int)
        d = dict(hh=f.hh,c=f.close,k=f.on.astype(bool),passed=f.passed,row=f.row,
                 week=(days+3)//7,month=g['month'][::9],fresh=f.fresh)
        for field in ('o','c','k','div'):
            d['hour_'+field] = g[field].reshape(-1,9,17)
        base,alarms = dated148.schedule(148,d)
        core = base['C'],alarms['C']
        rights,marks = {'H':core[0]},{'H':core[1]}
        for key in 'ABCDEF':
            sim = compare(n,d,g,core,key,(1,1))
            rights[key],marks[key] = sim['team'],sim['event']
            cache[key] = sim
        cache.update(d=d,core=core,n=n)
        return rights,marks,np.flatnonzero(f.row)
    def book(f,g,signal,key,delays):
        if key in ('K0','K1','H'):
            return dated148.book(f,g,signal,key,delays)
        sim = cache[key]
        if 'held' in sim and delays!=(1,1):
            sim = compare(cache['n'],cache['d'],g,cache['core'],key,delays)
        g['right'] = np.repeat(sim['team'],9,axis=0)
        with restrict(~cache['core'][0].repeat(9,axis=0)):
            w,x,details = dated148.book(f,g,signal,key,delays)
        for k in ('orders','fills','held'):
            if k in sim:
                np.testing.assert_array_equal(x[k],sim[k],err_msg=key+k)
        x.update(expired=sim['expired'],rolled=sim['rolled'],denied=sim['denied'],rights=g['right'],events=sim['event'],reasons=sim['reasons'])
        return w,x,details
    stack.enter_context(patch.object(dated148.r,'rank',rank))
    stack.enter_context(patch.object(s,'book70',book))


def check(n,d,cuts):
    with patch.object(gate4,'compare',compare):
        gate4.check(n,d,cuts=cuts)


if __name__=='__main__':
    s.main(int(sys.argv[1]),sys.argv[2],setup)
