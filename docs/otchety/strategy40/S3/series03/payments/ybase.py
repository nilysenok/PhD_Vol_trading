"""Append-only event verification and preserved books, S3 development 2015–2021 only."""
from pathlib import Path
from unittest.mock import patch
import subprocess
import os
import sys
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import paylock173
from payfields173 import archive,components
import flow3
from flow3 import S3,S2,X,s,r,series,digest,demand
import extra,payout100,money
from payreport173 import read

BASE = s.ROOT/'payments'
CANDIDATES = ('','ABC','ABC','ABC','AB')
ACTIVE = {0:'76A2 76B2 76C2',1:'108A 108B 108C',2:'134A 134B 134C',
          3:'135A 136C 147C',4:'138A 139A'}


def freeze(n):
    demand(n in ACTIVE,'group')
    fixed = {HERE.parent/t for t in paylock173.freeze()}
    fixed.update(HERE.glob('*.py'))
    fixed.update(HERE.glob('CARD*.md'))
    fixed.update(HERE.glob('CRIT*.md'))
    fixed.update(HERE.parent/name for name in ('logPAY173.jsonl','CHECKPAY173.md'))
    fixed.add(HERE/'METHOD.md')
    for num in range(n+1):
        fixed.add(HERE/f'ALLOW{num}.md')
        if num<n:
            for stem,suffix in (('REPORT','md'),('VERIFY','md'),('out','json'),('log','jsonl')):
                fixed.add(HERE/f'{stem}{num}.{suffix}')
            logs = list(map(json.loads,(HERE/f'log{num}.jsonl').read_text().splitlines()))
            folder = BASE/str(num)/logs[0]['attempt']
            demand(logs==series.log_entries(folder) and logs[-1]['event']=='COMPLETE','archive')
            demand(logs[-1]['result']==digest(folder/'result.json')==digest(HERE/f'out{num}.json'),
                   'prior result')
            demand(logs[-1]['result'] in (HERE/f'VERIFY{num}.md').read_text(),'prior verification')
            demand('## Влияние поправки' in (HERE/f'REPORT{num}.md').read_text(),'prior review')
            for name,sha in logs[0]['files'].items():
                demand(digest(HERE/name)==sha,name)
    for args in (['ls-files','--error-unmatch','--'],['diff','--exit-code','HEAD','--']):
        subprocess.run(['git',*args,*map(str,sorted(fixed))],cwd=HERE,check=True,stdout=subprocess.DEVNULL)
    return {os.path.relpath(f,HERE):digest(f) for f in sorted(fixed)}


def panel(folder,n):
    log = series.log_entries(folder)
    demand(len(log)==1 and log[0]['event']=='START' and log[0]['number']==n and
           log[0]['attempt']==folder.name and folder==BASE/str(n)/folder.name and
           log[0]['files']==freeze(n),'current attempt')
    pins = list(map(json.loads,(S3/'attempt02.jsonl').read_text().splitlines()))
    demand(pins[1]['past']==[digest(p) for p in r.PAST],'input history')
    f = r.load()
    g = payout100.grid(f)
    with archive(130,'A') as z:
        clean = paylock173.confirmed(g,z['main_paid'],z['main_known'])
    return f,g,clean


def configured(g,models,extras=None):
    out = {'K0':(g['k'],g['right']),'K1':(g['k'],g['right'])}
    for key,(state,right) in models.items():
        demand(state.shape==right.shape==g['k'].shape and right.sum(1).max()<=3,'rights')
        out[key] = (state,right)
    return out,extras or {}


def run(folder,emit,n,prepare,history=None,score=None,weight=None):
    f,g,clean = panel(folder,n)
    mate = f.s4.copy(deep=True)
    prior = history(n,folder,f.ds[f.row]) if n else None
    emit('PANEL',control=f.error,dates=len(f.ds),last=str(f.ds[-1].date()),
         paid=int((g['div']>0).sum()),known=int((clean['div']>0).sum()),
         u6=len(prior[1]) if prior else None)
    model,extras = prepare(n,f,clean)
    emit('SIGNALS_AGREE',count=len(model),grid=list(g['o'].shape))
    books,ledger = {},{}
    for k,(state,rights) in model.items():
        cash = dict(g,right=rights)
        core = k in ('K0','K1') or k in tuple(CANDIDATES[n])
        books[k],ledger[k] = {},{}
        bins = dict(state=state,rights=rights,**extras.get(k,{}))
        if n and core:
            pos = {t:(state[:,j]&rights[:,j])[np.isfinite(g['o'][:,j])].astype(float)
                   for j,t in enumerate(r.o.T)}
            close,nxt,q = r.o.evaluate(f.m,pos)
            if k in ('K0','K1'):
                pd.testing.assert_frame_equal(q,f.ref,check_exact=True)
            books[k].update(close=close,next=nxt)
        for label,lag in r.DELAYS.items():
            if label!='main' and not core:
                continue
            if weight and k not in ('K0','K1'):
                x,v = weight(n,k,clean,lag)
                w,trades,detail = money.book(f,cash,v,x)
                bins[label+'_weight'] = v
                if label=='main':
                    bins['trades'] = trades
            else:
                name = 'K0' if n==1 and k in ('A1','B1','C1') else k
                w,x,detail = s.book70(f,cash,state,name,lag)
                v = x['held']
            books[k][label] = w
            ledger[k][label] = detail
            for field,arr in x.items():
                bins[label+'_'+field] = arr
            for field in ('P','G','C','E','M'):
                bins[label+'_'+field] = getattr(w,field)
            if label=='main':
                bins.update(extra.decompose(f,cash,dict(held=v),w))
        path = folder/(k+'.npz')
        with path.open('xb') as out:
            np.savez_compressed(out,**bins)
        emit('PAIR_AGREES',name=k,output=digest(path))
    results = score(n,f,books,prior) if n else {}
    demand(mate.equals(f.s4) and digest(r.DEST/'s4.parquet')==json.loads(
           (S3/'INPUT70.json').read_text())['local']['s4'],'S4 input')
    return dict(candidates=results,ledger=ledger,s4_unchanged=True,control_error=f.error)


def main(n,attempt,calc):
    with patch.object(series,'ROOT',BASE),patch.object(series,'calc',calc), \
         patch.object(series,'freeze',freeze),patch.object(r.stats70,'_bootstrap_limits',flow3.limits):
        series.main(n,attempt)
