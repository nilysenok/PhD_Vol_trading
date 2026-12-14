"""Independent K351–353 frozen early directions and causal scalar trust."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import json
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked345',Path(__file__).with_name('krugi345_347.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (348,349,350)}
metrics.old.RULES.update(RULES)
NUMERICAL=[]


@lru_cache(None)
def beta_file():
    report=json.loads((ROOT/'proverka/EARLY_348_CHECK.json').read_text());assert report['status']=='PASS'
    path=ROOT/'early_348/BETA.json';choice=ROOT/'early_345/CHOICE.json';card=ROOT/'kartochki/K351_353_krugi348_350.md'
    for key,p in [('beta_sha256',path),('choice_sha256',choice),('card_sha256',card)]:assert report[key]==hashlib.sha256(p.read_bytes()).hexdigest()
    return json.loads(path.read_text())


def lookup(frame,dates):
    total=frame.groupby('tp')[['s','q']].sum().cumsum();pos=total.index.searchsorted(dates,side='left')
    return np.vstack([np.zeros((1,2)),total.to_numpy()])[pos]


def trust(frame,u):
    u=np.asarray(u,float);y=np.clip(frame.rv.to_numpy(float)/frame[BASE].to_numpy(float),.125,8.)-1
    table=pd.DataFrame({'ticker':frame.ticker.to_numpy(),'tp':frame.tp.to_numpy(),'s':u*y,'q':u*u})
    total=lookup(table,frame.date);market=np.clip((1+total[:,0])/(1+total[:,1]),0.,1.);personal=np.empty(len(frame))
    for ticker,ix in frame.groupby('ticker',sort=False).indices.items():
        local=lookup(table.loc[table.ticker.eq(ticker)],frame.iloc[ix].date)
        personal[ix]=np.clip((market[ix]+local[:,0])/(1+local[:,1]),0.,1.)
    assert np.isfinite(market).all() and np.isfinite(personal).all()
    return dict(P5=np.ones(len(frame)),P22=market,P63=personal)


def transfer(x,beta,intensity):
    u=np.clip(np.sum(np.asarray(x)*np.asarray(beta),axis=1),-np.log(2),np.log(2))
    a=np.asarray(intensity);return u,a[:,None]*np.asarray(beta),a*u


@lru_cache(None)
def frozen(period,h):
    p=old.old.frozen(period,h).copy();stored=pd.read_parquet(DATA/f'krug_152/{BASE}_{period}_h{h}.parquet')
    pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],stored[['ticker','date','tp','rv']],check_exact=True)
    for col in ('C','M','L','w','D','state','f_harj',BASE):
        np.testing.assert_allclose(p[col],stored[col],rtol=1e-12,atol=1e-14);p[col]=stored[col].to_numpy()
    return p


@lru_cache(None)
def forecasts(period,h,n):
    stored_beta=beta_file();base=frozen(period,h);x,date=old.selected_features(base,h,n-3,period)
    beta=np.asarray(stored_beta['T2019' if period=='T2019' else 'full'][str(h)][str(n)])
    u=np.clip(np.sum(x*beta,axis=1),-np.log(2),np.log(2));intensities=trust(base,u);out={}
    for rule in RULES[n]:
        a=intensities[rule];u,b,B=transfer(x,beta,a);p=base.copy()
        p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=b;p['B']=B;p['u']=u;p['trust']=a;p['source_date']=date
        name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)
        saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
        pd.testing.assert_series_equal(p.source_date,saved.source_date,check_names=False,check_exact=True)
        for col in ('x1','x2','x3','b1','b2','b3','B','u','trust',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,max_dx=float(abs(x-saved[['x1','x2','x3']].to_numpy()).max()),max_db=float(abs(b-saved[['b1','b2','b3']].to_numpy()).max()),max_dtrust=float(abs(a-saved.trust).max()),max_du=float(abs(u-saved.u).max()),max_dforecast=float(abs(p[name]-saved[name]).max()),minimum_trust=float(a.min()),maximum_trust=float(a.max()),preclip_rows=int((abs(np.sum(x*beta,axis=1))>np.log(2)).sum()),equal_base=int(saved[name].eq(saved[BASE]).sum()),rows=len(p)))
        out[rule]=p
    return out


def channels(n):
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h,n)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();saved=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,saved.index);np.testing.assert_allclose(own.to_numpy(),saved[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14)
    print(n,'CHANNELS: mean|x|, mean|x*a*beta| before clip(u),all3 horizons PASS',flush=True)


def audit(n,benchmarks=True):
    beta_file()
    metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B','u','trust'))
    core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
    if benchmarks:
        for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
    channels(n);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/TRANSFER_NUMERICS_{n}.csv',index=False)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='*',type=int,choices=RULES);p.add_argument('--no-benchmarks',action='store_true');args=p.parse_args()
    for n in args.n or [348]:audit(n,not args.no_benchmarks)
