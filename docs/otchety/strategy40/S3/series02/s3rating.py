"""Monthly ranking with no access to the next session inside either scoring function."""
import importlib
import sys
import json
from unittest.mock import patch
import s3stage as s
import phase
from panel70 import demand,o,HERE,DEST,digest
import numpy as np
import pandas as pd

r = s.r


def matched(n,d):
    modules = [importlib.import_module(prefix+str(n)) for prefix in ('rules','peer')]
    a,b = (mod.score(d) for mod in modules)
    demand(a.keys()==b.keys() and set('ABC')<=a.keys(),'labels')
    values = {}
    for key in a:
        x,y = np.array(a[key],float),np.array(b[key],float)
        demand(x.shape==y.shape==(17,) and not np.isinf(x).any(),'vector')
        np.testing.assert_allclose(x,y,atol=1e-11,rtol=0,equal_nan=True,err_msg=key)
        values[key] = x.round(12)
        np.testing.assert_array_equal(values[key],y.round(12),err_msg=key)
        values[key][~d['fresh'][-1]] = np.nan
    for key in 'ABC':
        values.setdefault(key+'2',np.where(np.isfinite(values[key]),d['hh'][-1],np.nan))
    return values


def rank(n,f,g):
    days = len(f.ds)
    t = np.flatnonzero(f.reset&f.row)
    payout = np.log1p(g['div']/np.where(np.isfinite(g['o']),g['o'],1.)).reshape(-1,9,17).sum(1)
    panels = dict(c=f.close,k=f.on.astype(bool),fresh=f.fresh,hh=f.hh,passed=f.passed,row=f.row,
                  right=f.seat,month=g['month'][::9],paid=payout)
    scores,picks = {},{}
    for i in t:
        require = sorted(range(17),key=lambda j:-f.hh[i-1,j])[:3]
        demand(set(np.where(f.seat[i])[0])=={j for j in require if f.passed[i-1,j]},'original seats')
        data = {k:v[:i] for k,v in panels.items()}
        data.update(h1=g['c'][:9*i],h1k=g['k'][:9*i],h1o=g['o'][:9*i])
        data['previous'] = {k:v[t[t<i][-1]].copy() for k,v in picks.items()}
        for v in data.values():
            if isinstance(v,np.ndarray):
                v.flags.writeable = False
        candidates = matched(n,data)
        if scores:
            demand(candidates.keys()==scores.keys(),'consistent labels')
        for k,score in candidates.items():
            scores.setdefault(k,np.full((days,17),np.nan))[i] = score
            selected = picks.setdefault(k,np.zeros((days,17),bool))[i]
            good = np.isfinite(score)&(score>0)
            first = np.argsort(-np.where(good,score,-np.inf),kind='stable')[:3]
            selected[first] = good[first]&f.passed[i-1,first]
            order = sorted(np.flatnonzero(good),key=lambda j:-score[j])[:3]
            demand(set(np.where(selected)[0])=={j for j in order if f.passed[i-1,j]},k+' rank')
    rights = {k:v[f.start] for k,v in picks.items()}
    for k,v in rights.items():
        demand(not v[~f.row].any() and v.sum(1).max()<=3,'rights')
    return rights,scores,t


def calc(folder,emit,n):
    pinned = [json.loads(line) for line in (HERE/'attempt02.jsonl').read_text().splitlines()]
    demand(pinned[1]['past']==[digest(p) for p in r.PAST],'history')
    f = r.load()
    s4 = f.s4.copy(deep=True)
    g = r.grid(f)
    history = s.series.previous(n,folder,f.ds[f.row])
    emit('PANEL', control=f.error, dates=len(f.ds), last=str(f.ds[-1].date()),u6=len(history[1]))
    rights,scores,decisions = rank(n,f,g)
    models = dict(K0=f.seat,K1=f.seat,**rights)
    emit('SIGNALS_AGREE',count=len(models),grid=list(g['o'].shape))
    books,details = {},{}
    for k,active in models.items():
        grid = dict(g,right=np.repeat(active,9,axis=0))
        signal = grid['k']
        books[k],details[k] = {},{}
        bins = dict(state=signal,rights=grid['right'],decisions=decisions,
                    passed=f.passed[decisions-1],on=f.on[decisions-1],months=g['month'][::9])
        if k in scores:
            bins.update(ranking=scores[k][decisions])
        if k in r.stats70.NAMES:
            pos = {t:(signal[:,j]&grid['right'][:,j])[np.isfinite(grid['o'][:,j])].astype(float)
                   for j,t in enumerate(o.T)}
            close,nxt,q = o.evaluate(f.m,pos)
            if k in ('K0','K1'):
                pd.testing.assert_frame_equal(q,f.ref,check_exact=True)
            books[k].update(close=close,next=nxt)
        for scenario,delays in r.DELAYS.items():
            if k not in r.stats70.NAMES and scenario!='main':
                continue
            w,x,d = s.book70(f,grid,signal,k,delays)
            demand(not ((x['fills']>0)&~grid['right']).any(),'purchase outside rights')
            books[k][scenario] = w
            details[k][scenario] = d
            for key,arr in x.items():
                bins[scenario+'_'+key] = arr
            for key in ('P','G','C','E','M'):
                bins[scenario+'_'+key] = getattr(w,key)
            if scenario=='main':
                bins.update(phase.decompose(f,grid,x,w))
        path = folder/(k+'.npz')
        np.savez_compressed(path,**bins)
        emit('PAIR_AGREES',name=k,output=digest(path))
    result = r.stats70.summarize(f,books)
    s.series.describe(f,books,result,details,n,history)
    demand(f.s4.equals(s4) and digest(DEST/'s4.parquet')==json.loads(
        (HERE/'INPUT70.json').read_text())['local']['s4'],'S4 input')
    return dict(candidates=result,ledger=details,s4_unchanged=True,control_error=f.error)


def setup(stack):
    stack.enter_context(patch.object(s.series,'calc',calc))


if __name__=='__main__':
    s.main(int(sys.argv[1]),sys.argv[2],setup)
