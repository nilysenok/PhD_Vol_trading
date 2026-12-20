"""One rotation triad with per-execution eligibility and a hold-until-exit control."""
import json
from unittest.mock import patch
import sys
import numpy as np
import pandas as pd
import s3stage as s
import author70,peer70
import extra
import phase
import cycles86
import series
import importlib
from panel70 import demand, digest, o, HERE, DEST

r = series.r


def schedule(key,g,policy,stats,delays,peer=False):
    live = g['k']
    opening = g['o']
    actual = g['right'].copy()
    state = live.copy()
    extension = np.zeros_like(live)
    source = np.full(live.shape,-1,dtype=np.int8)
    waits = {}
    pending = np.zeros(17,bool)
    valid = np.isfinite(opening)
    hold = np.zeros(17,bool)
    denied = np.zeros_like(live)
    months = g['month']
    entry,exit_ = delays if delays is not None else (1,1)
    if delays is not None:
        if peer:
            q = peer70.PositionQueue(opening,state,actual,months,entry,exit_,False)
        else:
            q = author70._Queue(17)
            orders = np.zeros_like(live,dtype=np.int8)
            fills = np.zeros_like(orders)
    model = np.zeros_like(live)
    total = 0
    continuing = np.zeros(17,bool)

    def closing(i):
        if peer:
            q.observe_close(i,i%9==8)
        else:
            q.close(i,valid[i],state[i],actual[i],entry,exit_,orders[i])

    for t in range(len(live)):
        if delays is not None:
            if t and t%9==0:
                closing(t-1)
            hold = q.position if peer else q.held
            pending = q.sell_at>=0
        rollover = t>0 and months[t]!=months[t-1]
        if rollover:
            continuing,pairs = policy.selection(key,t,hold,pending,actual[t-1],g,stats)
            waits = {j:(i,None) for i,j in pairs}
            for i,j in pairs:
                source[t,j] = i
            total += len(pairs)
            extension[t] = continuing
        elif t:
            extension[t] = extension[t-1]
        actual[t] |= extension[t]
        if delays is not None:
            if peer:
                if rollover or not t:
                    q.rollover(t)
                q.fill_opening(t)
            else:
                if rollover:
                    q.change_right(t,actual[t-1],actual[t],state[t-1],True,entry,exit_,False)
                q.opening(t,opening[t],actual[t],fills[t])
            if t%9:
                closing(t-1)
        continuing &= live[t]
        for j,(i,sold) in waits.items():
            if sold is None and continuing[i] and valid[t,i]:
                if policy.release(key,t,i,j,g,stats):
                    continuing[i] = False
        state[t] &= ~extension[t] | continuing
        if delays is None:
            hold = hold & (~valid[t] | (state[t]&actual[t]))
        for j,(i,sold) in list(waits.items()):
            if sold is None and not hold[i]:
                sold = t
                waits[j] = i,sold
            if sold is not None and policy.authorize(key,t,i,j,g,stats):
                del waits[j]
            else:
                state[t,j] = False
                denied[t,j] = True
        if delays is None:
            candidates = np.flatnonzero(~hold&valid[t]&state[t]&actual[t])
            hold[candidates[:3-int(hold.sum())]] = True
            model[t] = hold
    if delays is not None:
        closing(len(live)-1)
        expected = q.fills if peer else fills
    else:
        expected = model
    return state,actual,expected,extension,source,denied,total
def check(key,g,modules,stats,delays):
    a,b = (schedule(key,g,m,v,delays,idx==1) for idx,(m,v) in enumerate(zip(modules,stats)))
    for field,(x,y) in enumerate(zip(a,b)):
        np.testing.assert_array_equal(x,y,err_msg=f'{key} {delays} {field}')
    return a




def calc(folder,emit,n):
    demand(n==123,'round')
    pinned = [json.loads(line) for line in (HERE/'attempt02.jsonl').read_text().splitlines()]
    demand(pinned[1]['past']==[digest(p) for p in r.PAST],'history')
    f = r.load()
    s4 = f.s4.copy(deep=True)
    g = extra.grid(f)
    history = series.previous(n,folder,f.ds[f.row])
    emit('PANEL', control=f.error, dates=len(f.ds), last=str(f.ds[-1].date()),u6=len(history[1]))
    modules = [importlib.import_module(p+str(n)) for p in ('rules','peer')]
    stats = [m.measures(g,f) for m in modules]
    for i,(x,y) in enumerate(zip(*stats)):
        np.testing.assert_allclose(x,y,atol=1.1e-10,rtol=0,err_msg=f'feature {i}')
    models = {k:check(k,g,modules,stats,None)[2] for k in 'ABC'}
    keys = ('K0','K1','A','B','C','H','F')
    emit('SIGNALS_AGREE',count=7,grid=list(g['o'].shape))
    books,details = {},{}
    for k in keys:
        books[k],details[k] = {},{}
        bins = dict(original_right=g['right'],base_signal=g['k'])
        if k=='F':
            bins.update(previous=stats[0][0],applied=stats[0][1])
        if k not in ('H','F'):
            model = models[k] if k in models else (g['k']&g['right'])
            pos = {t:model[np.isfinite(g['o'][:,j]),j].astype(float) for j,t in enumerate(o.T)}
            close,nxt,q = o.evaluate(f.m,pos)
            if k in ('K0','K1'):
                pd.testing.assert_frame_equal(q,f.ref,check_exact=True)
            books[k].update(close=close,next=nxt)
            bins['model'] = model
        for scenario,delays in r.DELAYS.items():
            if k in ('H','F') and scenario!='main':
                continue
            if k in ('K0','K1'):
                st,rights = g['k'],g['right']
            else:
                st,rights,fills,ext,source,denied,count = check(k,g,modules,stats,delays)
                for name,val in dict(extension=ext,source=source,denied=denied,pairs=count).items():
                    bins[scenario+'_'+name] = val
            w,x,d = r.book(f,dict(g,right=rights),st,k,delays)
            if k not in ('K0','K1'):
                np.testing.assert_array_equal(x['fills'],fills)
            books[k][scenario] = w
            details[k][scenario] = d
            for key,arr in dict(x,rights=rights,signal=st).items():
                bins[scenario+'_'+key] = arr
            for key in ('P','G','C','E','M'):
                bins[scenario+'_'+key] = getattr(w,key)
            if scenario=='main':
                bins['state'] = st
                bins.update(phase.decompose(f,g,x,w))
                if k in ("A","B","C"):
                    bins.update(cycles86.alternative(g,x,source,bins["trades"],"none"))
        path = folder/(k+'.npz')
        np.savez_compressed(path,**bins)
        emit('PAIR_AGREES',name=k,output=digest(path))
    result = r.stats70.summarize(f,books)
    series.describe(f,books,result,details,n,history)
    demand(f.s4.equals(s4) and digest(DEST/'s4.parquet')==json.loads(
        (HERE/'INPUT70.json').read_text())['local']['s4'],'S4 input')
    return dict(candidates=result,ledger=details,s4_unchanged=True,control_error=f.error)


def setup(stack):
    stack.enter_context(patch.object(series,'calc',calc))
    stack.enter_context(patch.object(r,'book',s.book70))


if __name__=='__main__':
    s.main(int(sys.argv[1]),sys.argv[2],setup)
