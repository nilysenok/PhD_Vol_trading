"""Ranking only. The original observation and order engines are unchanged."""
import importlib
import json
import sys
import numpy as np
import pandas as pd
from unittest.mock import patch
import series
import extra
from panel70 import demand, digest, o, HERE, DEST

r = series.r


def ranks(n,f):
    mods = [importlib.import_module(prefix+str(n)) for prefix in ('rules','peer')]
    scores = np.full((3,len(f.ds),17),-np.inf)
    for i in np.flatnonzero(f.reset):
        if not i or not f.row[i]:
            continue
        for j in range(17):
            if not f.fresh[i-1,j]:
                continue
            close = f.close[:i,j][f.fresh[:i,j]][-127:]
            if len(close)<127:
                continue
            a,b = [np.array(mod.score(close,f.on[i-1,j])) for mod in mods]
            np.testing.assert_allclose(a,b,rtol=0,atol=1e-12)
            scores[:,i,j] = np.round(a,12)
            demand(np.isfinite(a).all(),'ranking input')
    rights = {}
    for k,score in zip('ABC',scores):
        for suffix,order in (('',np.arange(17)),('2',np.arange(16,-1,-1))):
            selected = np.zeros_like(f.seat)
            for i in np.flatnonzero(f.reset&f.row):
                s = score[i]
                pick = order[np.argsort(-s[order],kind='stable')[:3]]
                selected[i,pick] = (s[pick]>0)&f.passed[i-1,pick]
                ref = sorted((j for j in order if s[j]>0),key=lambda j:-s[j])[:3]
                demand(set(np.where(selected[i])[0])=={j for j in ref if f.passed[i-1,j]},'rank')
            rights[k+suffix] = selected[f.start]
            demand(rights[k+suffix].sum(1).max()<=3,'rights')
        rights[k+'1'] = rights[k]
        rights[k+'0'] = f.seat
    return rights,scores


def calc(folder,emit,n):
    demand(n in (79,80),'round')
    pinned = [json.loads(line) for line in (HERE/'attempt02.jsonl').read_text().splitlines()]
    demand(pinned[1]['past']==[digest(p) for p in r.PAST],'history')
    f = r.load()
    s4 = f.s4.copy(deep=True)
    g = extra.grid(f)
    history = series.previous(n,folder,f.ds[f.row])
    emit('PANEL', control=f.error, dates=len(f.ds), last=str(f.ds[-1].date()),u6=len(history[1]))
    rights,scores = ranks(n,f)
    pins = dict(K0=f.seat,K1=f.seat,**rights)
    for i in np.flatnonzero(f.reset&f.row):
        original = sorted(range(17),key=lambda j:-f.hh[i-1,j])[:3]
        demand(set(np.where(f.seat[i])[0])=={j for j in original if f.passed[i-1,j]},'old rank')
    emit('SIGNALS_AGREE',count=len(pins),grid=list(g['o'].shape))
    books,details = {},{}
    for k in ('K0','K1','A','B','C','A0','B0','C0','A1','B1','C1','A2','B2','C2'):
        grid = dict(g,right=np.repeat(pins[k],9,axis=0))
        bins = dict(state=g['k'],rights=pins[k])
        if k in 'ABC':
            bins.update(ranking=scores['ABC'.index(k)])
        books[k],details[k] = {},{}
        if k in r.stats70.NAMES:
            pos = {t:(g['k'][:,j]&grid['right'][:,j])[np.isfinite(g['o'][:,j])].astype(float)
                   for j,t in enumerate(o.T)}
            close,nxt,q = o.evaluate(f.m,pos)
            if k in ('K0','K1'):
                pd.testing.assert_frame_equal(q,f.ref,check_exact=True)
            books[k].update(close=close,next=nxt)
        for scenario,delays in r.DELAYS.items():
            if k not in r.stats70.NAMES and scenario!='main':
                continue
            if k.endswith('0') and k!='K0':
                with np.load(folder/'K1.npz') as control:
                    bins.update({s:control[s] for s in control.files if not s.startswith(('entry_','exit_','both_'))})
                books[k]['main'] = books['K1']['main']
                details[k]['main'] = details['K1']['main']
                continue
            w,x,d = r.book(f,grid,g['k'],'K0' if k.endswith('1') and k!='K1' else k,delays)
            books[k][scenario] = w
            details[k][scenario] = d
            for key,arr in x.items():
                bins[scenario+'_'+key] = arr
            for key in ('P','G','C','E','M'):
                bins[scenario+'_'+key] = getattr(w,key)
            if scenario=='main':
                bins.update(extra.decompose(f,grid,x,w))
        path = folder/(k+'.npz')
        np.savez_compressed(path,**bins)
        emit('PAIR_AGREES',name=k,output=digest(path))
    result = r.stats70.summarize(f,books)
    series.describe(f,books,result,details,n,history)
    demand(f.s4.equals(s4) and digest(DEST/'s4.parquet')==json.loads(
        (HERE/'INPUT70.json').read_text())['local']['s4'],'S4 input')
    return dict(candidates=result,ledger=details,s4_unchanged=True,control_error=f.error)


if __name__=='__main__':
    with patch.object(series,'calc',calc):
        series.main(int(sys.argv[1]),sys.argv[2])
