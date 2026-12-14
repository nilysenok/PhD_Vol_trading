"""Independent state features, convex optimization and early selection."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import json
import hashlib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
spec=importlib.util.spec_from_file_location('prev',Path(__file__).with_name('krugi39_41.py'))
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
ROOT=prev.ROOT
NUM=['rv','rv_morning','rv_midday','rv_evening','rsv_neg','jump']
BASE=['d1','d5','d22','logB']
FEATURES={66:{'A':['am','pm'],'B':['diff','abs_diff'],'C':['am','pm','mid','concentration']},67:{'A':['down','jump_share'],'B':['down_jump','up_jump'],'C':['down','jump_share','down_jump','up_jump']},68:{'A':['m','q'],'B':['breadth','bm'],'C':['m','q','breadth','interaction']}}
for n in (69,70,71):FEATURES[n]={'A':FEATURES[66]['C'],'B':FEATURES[67]['C'],'C':FEATURES[68]['C']}


@lru_cache(None)
def source(end):
    p=pd.read_parquet(prev.PRICE,columns=['ticker','date']+NUM,filters=[('date','<=',pd.Timestamp(end))])
    assert p.ticker.nunique()==17 and not p.duplicated(['ticker','date']).any()
    return p.sort_values(['ticker','date']).reset_index(drop=True)


def state(raw):
    result=[]
    for ticker,g in raw.groupby('ticker',sort=False):
        rv=g.rv.to_numpy();b=np.full(len(g),np.nan)
        for i in range(len(g)):
            window=rv[max(0,i-62):i+1];positive=window[(window>0)&np.isfinite(window)]
            if len(positive)>=32:b[i]=np.median(positive)
        x=g[['ticker','date']].rename(columns={'date':'observed'}).copy();x['B']=b;x['logB']=np.log(np.maximum(b,1e-12))
        for n in (1,5,22):
            mean=np.full(len(g),np.nan)
            if len(g)>=n:mean[n-1:]=np.mean(np.lib.stride_tricks.sliding_window_view(rv,n),axis=1)
            x[f'd{n}']=np.log(np.maximum(mean/b,1e-12))
        for col,name in zip(NUM[1:],['am','mid','pm','down','jump_share']):x[name]=(g[col]/np.maximum(g.rv,1e-12)).fillna(0).to_numpy()
        x['diff']=x.am-x.pm;x['abs_diff']=abs(x['diff']);x['concentration']=x.am**2+x.mid**2+x.pm**2
        x['down_jump']=x.down*x.jump_share;x['up_jump']=(1-x.down)*x.jump_share
        result.append(x)
    return pd.concat(result,ignore_index=True)


def design(raw,keys):
    ending=state(raw);dates=np.sort(keys.date.unique());tickers=sorted(raw.ticker.unique())
    cols=[c for c in ending if c not in ('ticker','observed')];pieces=[]
    for ticker in tickers:
        history=ending.loc[ending.ticker.eq(ticker)].sort_values('observed')
        pos=history.observed.searchsorted(dates,side='left')-1;valid=pos>=0
        values=np.full((len(dates),len(cols)),np.nan);observed=np.full(len(dates),np.datetime64('NaT'),dtype='datetime64[ns]')
        values[valid]=history[cols].to_numpy()[pos[valid]];observed[valid]=history.observed.to_numpy()[pos[valid]]
        block=pd.DataFrame(values,columns=cols).assign(ticker=ticker,date=dates,observed=observed);pieces.append(block)
    grid=pd.concat(pieces,ignore_index=True);market=[]
    for date,g in grid.groupby('date',sort=False):
        finite=g.d1[np.isfinite(g.d1)].to_numpy()
        if len(finite)>=12:m=float(np.median(finite));q=float(np.quantile(finite,.75)-np.quantile(finite,.25));breadth=float(np.mean(finite>0))
        else:m=q=breadth=0.
        market.append(dict(date=date,m=m,q=q,breadth=breadth))
    grid=grid.merge(pd.DataFrame(market),on='date',validate='many_to_one')
    grid['bm']=grid.breadth*grid.m;grid['interaction']=grid.m*grid.d1
    return keys[['ticker','date']].merge(grid,on=['ticker','date'],how='left',validate='one_to_one')


@lru_cache(None)
def training(end,h):
    raw=source(end);x=design(raw,raw[['ticker','date']])
    labels=[]
    for ticker,g in raw.groupby('ticker',sort=False):
        block=g[['ticker','date']].copy();block['tp']=g.date.shift(-h);block['y']=g.rv.shift(-h);labels.append(block)
    x=x.merge(pd.concat(labels),on=['ticker','date'],validate='one_to_one')
    valid=x.y.gt(0)&np.isfinite(x.y)&np.isfinite(x[BASE]).all(axis=1)&x.tp.le(pd.Timestamp(end))
    return x.loc[valid].reset_index(drop=True)


def fit(p,extra,n):
    if n==69:p=p.loc[~(p.ticker.eq('IRAO')&p.tp.eq('2015-01-20'))].copy()
    columns=BASE+extra;raw=p[columns].fillna(0).to_numpy();mean=raw.mean(axis=0);scale=raw.std(axis=0)
    scale[scale<1e-10]=1.;x=np.column_stack([np.ones(len(raw)),np.clip((raw-mean)/scale,-5,5)])
    ratio=(p.y/p.B).to_numpy()
    if n==70:ratio=np.minimum(ratio,np.quantile(ratio,.995))
    elif n==71:
        for ticker,ix in p.groupby('ticker').indices.items():
            log=np.log(ratio[ix]);mid=np.median(log);cap=np.exp(mid+4*1.4826*np.median(abs(log-mid)));ratio[ix]=np.minimum(ratio[ix],cap)
    penalty=np.r_[0.,np.full(x.shape[1]-1,.02)]
    def evaluate(beta):
        z=np.einsum("ij,j->i",x,beta);w=ratio*np.exp(-z)
        value=float(np.mean(w+z)+.5*np.dot(penalty,beta*beta))
        gradient=np.einsum("ij,i->j",x,1-w)/len(x)+penalty*beta
        hessian=np.einsum("ij,ik,i->jk",x,x,w)/len(x)+np.diag(penalty)
        return value,gradient,hessian
    opt=minimize(lambda b:evaluate(b)[:2],np.zeros(x.shape[1]),method='BFGS',jac=True,options={'gtol':1e-9,'maxiter':1000})
    beta=opt.x.copy()
    for _ in range(8):
        value,gradient,hessian=evaluate(beta)
        if np.max(abs(gradient))<1e-10:break
        step=np.linalg.solve(hessian,gradient);candidate=beta-step
        if evaluate(candidate)[0]>value+1e-12:break
        beta=candidate
    value,gradient,_=evaluate(beta)
    assert np.max(abs(gradient))<1e-7
    return dict(columns=columns,mean=mean,scale=scale,beta=beta,count=len(p),last_tp=p.tp.max(),objective=value,grad=float(np.max(abs(gradient))))


def signal(p,model):
    values=p[model['columns']].fillna(0).to_numpy();z=np.sum(np.column_stack([np.ones(len(p)),np.clip((values-model['mean'])/model['scale'],-5,5)])*np.asarray(model['beta']),axis=1)
    return p.B.to_numpy()*np.exp(z)


def verify_model(p,extra,n,stored):
    own=fit(p,extra,n)
    for key in ('mean','scale'):np.testing.assert_allclose(own[key],stored[key],rtol=2e-12,atol=2e-13)
    assert own['columns']==stored['columns'] and own['count']==stored['count']
    assert str(own['last_tp'].date())==stored['last_tp']
    np.testing.assert_allclose(own['beta'],stored['beta'],rtol=2e-6,atol=2e-7)
    # Check the stored solution against independently reconstructed training data.
    adjusted=p.copy()
    if n==69:adjusted=adjusted.loc[~(adjusted.ticker.eq('IRAO')&adjusted.tp.eq('2015-01-20'))]
    cols=own['columns'];values=adjusted[cols].fillna(0).to_numpy()
    x=np.column_stack([np.ones(len(values)),np.clip((values-own['mean'])/own['scale'],-5,5)])
    ratio=(adjusted.y/adjusted.B).to_numpy()
    if n==70:ratio=np.minimum(ratio,np.quantile(ratio,.995))
    if n==71:
        for ticker,ix in adjusted.groupby('ticker').indices.items():
            v=np.log(ratio[ix]);mid=np.median(v);ratio[ix]=np.minimum(ratio[ix],np.exp(mid+4*1.4826*np.median(abs(v-mid))))
    beta=np.asarray(stored['beta']);gradient=np.einsum('ij,i->j',x,1-ratio*np.exp(-np.einsum('ij,j->i',x,beta)))/len(x)+np.r_[0.,.02*beta[1:]]
    assert np.max(abs(gradient))<2e-9,(n,np.max(abs(gradient)))
    return own


def selection(n):
    frozen=json.loads((ROOT/f'krug_{n}/SELECTION.json').read_text());maximum=0.
    for period in ('full','T2019'):
        s=frozen[period];year=2016 if period=='full' else 2018;totals=dict.fromkeys(FEATURES[n],0.);fitted={};frames={}
        for h in (1,5,22):
            p=training(f'{year}-12-31',h);frames[h]=p;tr=p.loc[p.tp.dt.year.lt(year)]
            va=p.loc[p.tp.dt.year.eq(year)&(p.date.dt.year.eq(year) if n>=69 else True)]
            if n>=69:assert tr.tp.max()<va.date.min()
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


def audit(n):
    frozen=selection(n);name=f'H{n}_V';root=ROOT/f'krug_{n}';data=Path('data/regen/gl3v_gibrid')/f'krug_{n}'
    rez=pd.read_csv(root/'REZ.csv').set_index(['h','period','pravilo']);dm=pd.read_csv(root/'ZNACH.csv').set_index(['h','period','pravilo'])
    cover=pd.read_csv(root/'COVERAGE.csv').set_index(['h','period']);err=pd.read_csv(root/'RMSE_MAE.csv').set_index(['h','period','pravilo'])
    annual=pd.read_csv(root/'PO_GODAM.csv').set_index(['h','period','pravilo','year']);papers=pd.read_csv(root/'PO_BUMAGAM.csv').set_index(['h','period','pravilo','ticker'])
    checked=0;maximum=0.;pvalues={}
    for period,end in [('full','2025-12-31'),('T2019','2019-12-31'),('extended','2026-02-03')]:
        raw=source(end)
        for h in (1,5,22):
            p=prev.source(period,h)
            status_spec=importlib.util.spec_from_file_location('status',Path(__file__).with_name('krugi42_44.py'));status=importlib.util.module_from_spec(status_spec);status_spec.loader.exec_module(status)
            events,prices=status.inputs();baseline=status.forecast(p,h,44,events,prices)
            x=design(raw,p[['ticker','date']]);model=frozen['T2019' if period=='T2019' else 'full']['models'][str(h)]
            assert pd.Timestamp(model['last_tp'])<p.date.min()
            S=signal(x,model);S[~np.isfinite(x[BASE]).all(axis=1)]=np.nan
            base=(.25*p.f_harj+.75*p.B).to_numpy();forecast=baseline.H44_W75+.5*(np.where(np.isnan(S),base,S)-base)
            saved=pd.read_parquet(data/f'{name}_{period}_h{h}.parquet')
            np.testing.assert_allclose(S,saved.S,rtol=2e-11,atol=2e-14,equal_nan=True)
            np.testing.assert_allclose(forecast,saved[name],rtol=2e-11,atol=2e-14)
            maximum=max(maximum,np.nanmax(abs(forecast-saved[name])));checked+=len(p)
            np.testing.assert_array_equal(x.observed,saved.observed);assert x.observed.lt(x.date).all()
            assert cover.loc[(h,period),'fallback']==np.isnan(S).sum()
            p[name]=forecast;p['baseline_reference']=baseline.H44_W75
            for label,g in [(period,p)]+([('full_bez2022',p.loc[p.date.dt.year.ne(2022)])] if period=='full' else []):
                key=(h,label,name);value=prev.a.old.qlike(g,name)
                np.testing.assert_allclose(value,rez.loc[key,'m17'],rtol=2e-11,atol=2e-14)
                np.testing.assert_allclose(value-prev.a.old.qlike(g,'baseline_reference'),rez.loc[key,'delta_vs_H44_W75'],rtol=2e-10,atol=2e-14)
                pvalues[key]=prev.a.old.pvalue(g,name,h)
                np.testing.assert_allclose(pvalues[key],dm.loc[key,'p2'],rtol=2e-9,atol=2e-14)
                np.testing.assert_allclose([np.sqrt(np.mean((g[name]-g.rv)**2)),np.mean(abs(g[name]-g.rv))],err.loc[key,['rmse','mae']],rtol=2e-11,atol=2e-14)
            for t,g in p.groupby('ticker'):np.testing.assert_allclose(prev.a.old.qlike(g,name),papers.loc[(h,period,name,t),'qlike'],rtol=2e-11,atol=2e-14)
            for y,g in p.groupby(p.date.dt.year):np.testing.assert_allclose(prev.a.old.qlike(g,name),annual.loc[(h,period,name,y),'m17'],rtol=2e-11,atol=2e-14)
    for periods,col in [(['full'],'p2_holm3'),(['extended'],'p2_holm3'),(['full','T2019','full_bez2022'],'p2_holm9')]:
        keys=[(h,p,name) for p in periods for h in (1,5,22)]
        np.testing.assert_allclose(prev.a.old.holm([pvalues[k] for k in keys]),[dm.loc[k,col] for k in keys],rtol=2e-9,atol=2e-14)
    pop=pd.read_csv(root/f'POPYTKI_k{n}.csv');opened=pd.read_csv(root/f'OTKRYTIYA_k{n}.csv');assert len(pop)==30 and len(opened)==6
    print(n,checked,'forecasts;maxdiff',maximum,'QLIKE/DM/Holm/metrics/registry PASS',flush=True)


if __name__=='__main__':
    import sys
    for n in list(map(int,sys.argv[1:])) or range(66,72):audit(n)
