"""Independent stock-bar state features, early selection and level replacement."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import json
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checked111',Path(__file__).with_name('krugi111_113.py'))
bars=importlib.util.module_from_spec(spec);spec.loader.exec_module(bars)
spec=importlib.util.spec_from_file_location('checked87',Path(__file__).with_name('krugi87_89.py'))
div=importlib.util.module_from_spec(spec);spec.loader.exec_module(div)
div.composite=bars.old.composite
prev=bars.prev;lead=bars.lead;ROOT=bars.ROOT;states=bars.states
BASE=states.BASE;OPTIONS={'A':['j1','j5','j22'],'B':[f'{prefix}{k}' for prefix in 'jm' for k in (1,5,22,63)]}
OPTIONS['C']=OPTIONS['B']+['up','up2','slope'];FEATURES={n:OPTIONS for n in range(123,129)}
signal=states.signal


@lru_cache(None)
def indicators(end):
    blocks=[]
    for ticker in bars.TICKERS:
        raw=pd.read_parquet(bars.DIR/f'{ticker}.parquet',columns=['timestamp','open','high','low','close'],filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),('timestamp','<',pd.Timestamp(end)+pd.Timedelta(days=1))])
        blocks.append(bars.clean(raw,ticker))
    p=pd.concat(blocks,ignore_index=True);p['return2']=p.r**2;p['gk']=2*np.log(2)*p['range']-(2*np.log(2)-1)*p.return2
    result={}
    for n,column in ((123,'return2'),(124,'gk')):
        g=p.groupby(['ticker','date'])[column].agg(['sum','count']);result[n]=g['sum'].where(g['count'].ge(24)&g['sum'].gt(0)).dropna()
    result[125]=bars.aggregate(p)[112]
    return result


def extra_features(x,J):
    own=x.copy();keys=pd.MultiIndex.from_frame(own[['ticker','date']])
    for N in (1,5,22,63):
        pieces=[]
        for ticker,g in J.groupby(level='ticker'):
            vals=g.to_numpy();means=np.full(len(vals),np.nan)
            if len(vals)>=N:means[N-1:]=np.lib.stride_tricks.sliding_window_view(vals,N).mean(axis=1)
            pieces.append(pd.Series(means,index=g.index))
        measure=pd.concat(pieces).reindex(keys).to_numpy();own[f'j{N}']=np.log(measure/own.B.to_numpy())
        group=own[f'j{N}'].groupby(own.date);own[f'm{N}']=group.transform('median').where(group.transform('count').ge(12))
    own['up']=np.maximum(0,own.j1-own.j22);own['up2']=own.up**2;own['slope']=own.j5-own.j63
    return own


@lru_cache(None)
def frame(end,n):
    raw=states.source(end);x=states.design(raw,raw[['ticker','date']]);kind=123+(n-123)%3
    return extra_features(x,indicators(end)[kind])


@lru_cache(None)
def training(end,h,n):
    raw=states.source(end);x=frame(end,n);shifted=raw.groupby('ticker')[['date','rv']].shift(-h)
    labels=raw[['ticker','date']].assign(tp=shifted.date,y=shifted.rv)
    x=x.merge(labels,on=['ticker','date'],validate='one_to_one');valid=x.y.gt(0)&np.isfinite(x.y)&np.isfinite(x[BASE]).all(axis=1)&x.tp.le(pd.Timestamp(end))
    return x.loc[valid].reset_index(drop=True)


def verify_model(p,extra,n,stored):
    own=states.fit(p,extra,n)
    for key in ('mean','scale'):np.testing.assert_allclose(own[key],stored[key],rtol=2e-12,atol=2e-13)
    assert own['columns']==stored['columns'] and own['count']==stored['count']
    assert str(own['last_tp'].date())==stored['last_tp']
    np.testing.assert_allclose(own['beta'],stored['beta'],rtol=2e-6,atol=2e-7)
    # Check the stored solution against independently reconstructed training data.
    adjusted=p.copy()
    if n==-1:adjusted=adjusted.loc[~(adjusted.ticker.eq('IRAO')&adjusted.tp.eq('2015-01-20'))]
    cols=own['columns'];values=adjusted[cols].fillna(0).to_numpy()
    x=np.column_stack([np.ones(len(values)),np.clip((values-own['mean'])/own['scale'],-5,5)])
    ratio=(adjusted.y/adjusted.B).to_numpy()
    if n==-2:ratio=np.minimum(ratio,np.quantile(ratio,.995))
    if n==-3:
        for ticker,ix in adjusted.groupby('ticker').indices.items():
            v=np.log(ratio[ix]);mid=np.median(v);ratio[ix]=np.minimum(ratio[ix],np.exp(mid+4*1.4826*np.median(abs(v-mid))))
    beta=np.asarray(stored['beta']);gradient=np.einsum('ij,i->j',x,1-ratio*np.exp(-np.einsum('ij,j->i',x,beta)))/len(x)+np.r_[0.,.02*beta[1:]]
    assert np.max(abs(gradient))<2e-9,(n,np.max(abs(gradient)))
    return own


def selection(n):
    frozen=json.loads((ROOT/f'krug_{n}/SELECTION.json').read_text());maximum=0.
    card='K126_128_krugi123_125.md' if n<126 else 'K129_131_krugi126_128.md'
    assert frozen['card_sha256']==hashlib.sha256((ROOT/'kartochki'/card).read_bytes()).hexdigest()
    for period in ('full','T2019'):
        s=frozen[period];year=2016 if period=='full' else 2018;totals=dict.fromkeys(FEATURES[n],0.);fitted={};frames={}
        for h in (1,5,22):
            p=training(f'{year}-12-31',h,n);frames[h]=p;tr=p.loc[p.tp.dt.year.lt(year)]
            va=p.loc[p.tp.dt.year.eq(year)&(p.date.dt.year.eq(year) if n>=126 else True)]
            if n>=126:assert tr.tp.max()<va.date.min()
            for k,extra in FEATURES[n].items():
                record=next(v for v in s['validation'] if v['h']==h and v['spec']==k)
                own=verify_model(tr,extra,n,record['train']);fitted[h,k]=own
                ratio=va.y/signal(va,own);value=float((ratio-1-np.log(ratio)).groupby(va.ticker).mean().mean())
                assert record['n']==len(va)
                np.testing.assert_allclose(value,record['m17'],rtol=2e-6,atol=2e-7)
                totals[k]+=value;maximum=max(maximum,abs(value-record['m17']))
        chosen=next(k for k in totals if totals[k]<=min(totals.values())+1e-10)
        assert chosen==s['chosen'],(n,period,chosen,s['chosen'])
        for h in (1,5,22):
            if period=='full':verify_model(frames[h],FEATURES[n][chosen],n,s['models'][str(h)])
            else:np.testing.assert_allclose(fitted[h,chosen]['beta'],s['models'][str(h)]['beta'],rtol=2e-6,atol=2e-7)
    print(n,'selection/independent optimizer/stored gradient PASS; max validation difference',maximum,flush=True)
    return frozen
