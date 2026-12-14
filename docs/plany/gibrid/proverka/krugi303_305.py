"""Independent K306–308 transition-state conditional risk calibration."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked216',Path(__file__).with_name('krugi216_218.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (303,304,305)}
LAGS={303:1,304:5,305:22}
metrics.old.RULES.update(RULES)


def transition(h1,query,lag):
    previous=np.full(len(query),4,dtype=np.int64)
    for ticker,ix in query.groupby('ticker',sort=False).indices.items():
        past=h1.loc[h1.ticker.eq(ticker)].sort_values('tp',kind='stable')
        assert not past.tp.duplicated().any(),(ticker,'ambiguous h1 target')
        end=np.searchsorted(past.tp.to_numpy(),query.iloc[ix].date.to_numpy(),side='left')
        valid=end>=lag
        previous[np.asarray(ix)[valid]]=past.state.to_numpy(dtype=np.int64)[end[valid]-lag]&3
    return 8*previous+query.state.to_numpy(dtype=np.int64)


def lookup(frame,dates):
    if frame.empty:return np.zeros((len(dates),2))
    total=frame.groupby('tp')[['v','count']].sum().cumsum()
    position=total.index.searchsorted(dates,side='left')
    return np.vstack([np.zeros((1,2)),total.to_numpy()])[position]


def update(history,groups,query,query_groups,k):
    response=np.clip(history.rv.to_numpy(float)/history[BASE].to_numpy(float),.125,8.)-1
    table=pd.DataFrame({'ticker':history.ticker.to_numpy(),'tp':history.tp.to_numpy(),'group':groups,'v':response,'count':np.ones(len(history))})
    market=np.zeros(len(query));personal=np.zeros(len(query))
    for group in np.unique(query_groups):
        positions=np.flatnonzero(query_groups==group);eligible=table.loc[table.group.eq(group)]
        total=lookup(eligible,query.iloc[positions].date)
        market[positions]=total[:,0]/(17+total[:,1])
        for ticker in query.iloc[positions].ticker.unique():
            ix=positions[query.iloc[positions].ticker.to_numpy()==ticker]
            local=lookup(eligible.loc[eligible.ticker.eq(ticker)],query.iloc[ix].date)
            personal[ix]=(local[:,0]+k*market[ix])/(k+local[:,1])
    assert np.isfinite(personal).all() and (personal>-1).all()
    return market,personal,np.clip(np.log1p(personal),-np.log(2),np.log(2))


def forecast(p,B):
    return p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)


def forecasts(period,h,n):
    base=old.frozen(period,h);h1=old.frozen(period,1);groups=transition(h1,base,LAGS[n]);out={}
    for rule in RULES[n]:
        p=base.copy();p['Sgroup']=groups
        p['deltaM'],p['deltaI'],p['B']=update(base,groups,base,groups,int(rule[1:]))
        p[f'H{n}_{rule}']=forecast(p,p.B.to_numpy());out[rule]=p
    return out


def audit(n,benchmarks=True):
    metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'Sgroup','deltaM','deltaI','B'))
    core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n)
    metrics.old.rmse_comparison(n)
    if benchmarks:
        for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='*',type=int,choices=RULES)
    p.add_argument('--no-benchmarks',action='store_true');args=p.parse_args()
    for n in args.n or RULES:audit(n,not args.no_benchmarks)
