"""Independent K321–323 pair-jump network and three-channel calibration."""
from pathlib import Path
from functools import lru_cache
from fractions import Fraction
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked315',Path(__file__).with_name('krugi315_317.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (318,319,320)}
ENDS={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}
UNIVERSE=tuple('AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split())
metrics.old.RULES.update(RULES)
BOUNDARIES={}


def complete(raw,universe=UNIVERSE):
    p=raw.loc[raw.date.ge('2014-01-01')].copy()
    assert set(p.ticker)<=set(universe) and not p.duplicated(['ticker','date']).any()
    valid=np.isfinite(p.rv.to_numpy())&np.isfinite(p.jump.to_numpy())
    p['J']=np.where(valid,(p.rv.to_numpy()>0)&(p.jump.to_numpy()>=p.rv.to_numpy()/2),np.nan)
    table=p.pivot(index='date',columns='ticker',values='J').reindex(columns=list(universe)).dropna().sort_index()
    return table.astype(np.int64)


def strength(success,condition):
    assert success.shape==condition.shape and success.ndim==2
    length,m=success.shape
    yes=condition.sum(axis=0,dtype=np.int64)[None,:]
    both=success.T@condition
    all_success=success.sum(axis=0,dtype=np.int64)[:,None]
    no=length-yes;without=all_success-both
    numerator=(1+both)*(2+no)-(1+without)*(2+yes)
    numerator=np.maximum(numerator,0);np.fill_diagonal(numerator,0)
    denominator=np.broadcast_to((2+yes)*(2+no),(m,m)).copy()
    return numerator.astype(np.int64),denominator.astype(np.int64)


def window(j,t,lag,offset=0):
    stop=max(0,t-offset);start=max(0,stop-252)
    if lag:start=max(1,start)
    if start>=stop:return strength(j[:0],j[:0])
    return strength(j[start:stop],j[start-lag:stop-lag])


def exact_ratio(numerator,denominator,active):
    weights=[Fraction(int(x),int(y)) for x,y in zip(numerator,denominator)]
    total=sum(weights,Fraction(0));hit=sum((w for w,z in zip(weights,active) if z),Fraction(0))
    if not total or not hit:return 0.,0,'zero'
    ratio=hit/total;half=Fraction(1,2)
    state=1 if ratio<half else 2
    value=float(ratio)
    if ratio<half and value==.5:value=np.nextafter(.5,0.)
    return value,state,'equal' if ratio==half else 'below' if ratio<half else 'above'


def exposure(j,n):
    j=np.asarray(j,dtype=np.int64);assert ((j==0)|(j==1)).all()
    value=np.zeros(j.shape);state=np.zeros(j.shape,dtype=np.int64);counts=dict(fraction_checks=0,equal=0,below=0,above=0)
    for t in range(len(j)):
        num,den=window(j,t,int(n!=318))
        if n==320:
            earlier_num,earlier_den=window(j,t,1,252)
            choose=earlier_num*den<num*earlier_den
            num=np.where(choose,earlier_num,num);den=np.where(choose,earlier_den,den)
        weights=num/den;total=weights.sum(axis=1);hit=weights@j[t]
        e=np.divide(hit,total,out=np.zeros(len(total)),where=total>0)
        a=(e>0).astype(np.int64)+(e>=.5).astype(np.int64)
        # Tolerance selects exact arithmetic only; it never chooses a regime.
        for i in np.flatnonzero(abs(e-.5)<1e-10):
            e[i],a[i],relation=exact_ratio(num[i],den[i],j[t])
            counts['fraction_checks']+=1;counts[relation]+=1
        value[t]=e;state[t]=a
    return value,state,counts


@lru_cache(None)
def network(period,n):
    raw=old.label_source(ENDS[period]);assert raw.date.le(ENDS[period]).all()
    table=complete(raw);E,A,counts=exposure(table.to_numpy(),n)
    BOUNDARIES[period,n]=dict(period=period,round=n,complete_sessions=len(table),**counts)
    return table.index,E,A


def features(raw,query,n,universe=UNIVERSE):
    table=complete(raw,universe);E,A,_=exposure(table.to_numpy(),n)
    return align(table.index,E,A,query,universe)


def align(dates,E,A,query,universe=UNIVERSE):
    position=dates.searchsorted(query.date,side='left');paper=np.array([universe.index(t) for t in query.ticker])
    return np.vstack([np.zeros((1,len(universe))),E])[position,paper],np.vstack([np.zeros((1,len(universe)),dtype=int),A])[position,paper]


@lru_cache(None)
def frozen(period,h):
    p=old.old.frozen(period,h).copy();stored=pd.read_parquet(DATA/f'krug_152/{BASE}_{period}_h{h}.parquet')
    pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],stored[['ticker','date','tp','rv']],check_exact=True)
    for col in ('C','M','L','w','D','state','f_harj',BASE):
        np.testing.assert_allclose(p[col],stored[col],rtol=1e-12,atol=1e-14);p[col]=stored[col].to_numpy()
    return p


@lru_cache(None)
def jump_labels(period,h):
    p=frozen(period,h);end=max(p.date.max(),p.tp.max());assert end<=pd.Timestamp('2026-02-03')
    raw=old.label_source(end).rename(columns={'date':'tp','rv':'raw_rv'})
    linked=p[['ticker','tp','rv']].merge(raw,on=['ticker','tp'],how='left',validate='one_to_one')
    np.testing.assert_allclose(linked.rv,linked.raw_rv,rtol=1e-12,atol=1e-14)
    jump=linked.jump.to_numpy();assert np.isfinite(jump).all() and (jump>=0).all() and (jump<=p.rv).all()
    return jump


def forecasts(period,h,n):
    p=frozen(period,h);dates,E,A=network(period,n);exposure_now,a=align(dates,E,A,p);jump=jump_labels(period,h)
    zero=np.zeros(len(p),dtype=int);groups=(zero,2*a+(p.state.to_numpy(int)&1),4*a+(p.state.to_numpy(int)&2))
    targets=((p.rv.to_numpy()-jump)/p[BASE].to_numpy(),(jump>0).astype(float),jump/p[BASE].to_numpy())
    out={}
    for rule in RULES[n]:
        k=int(rule[1:]);values=[];unconditional=[]
        for y,g,prior,mask in zip(targets,groups,(1.,0.,0.),(None,None,jump>0)):
            values.append(old.estimate(p,y,g,p,g,k,prior,mask))
            unconditional.append(old.estimate(p,y,zero,p,zero,k,prior,mask))
        np.testing.assert_array_equal(values[0],unconditional[0])
        q=p.copy();q['E']=exposure_now;q[['gC','gP','gS']]=np.column_stack(groups)
        q[['normal','prob','sizeJ']]=np.column_stack(values);q[['normal0','prob0','sizeJ0']]=np.column_stack(unconditional)
        R=q.normal+q.prob*q.sizeJ;R0=q.normal0+q.prob0*q.sizeJ0
        assert R.gt(0).all() and R0.gt(0).all()
        q['B']=np.clip(np.log(R/R0),-np.log(2),np.log(2))
        q[f'H{n}_{rule}']=q.C*(q.M*(q.w*q.f_harj+(1-q.w)*q.L)*np.exp(q.B)+q.D);out[rule]=q
    return out


def channels(n):
    p=forecasts('T2019',22,n)['P22'];parts=np.column_stack([p.normal-p.normal0,
        (p.prob-p.prob0)*(p.sizeJ+p.sizeJ0)/2,(p.sizeJ-p.sizeJ0)*(p.prob+p.prob0)/2])
    np.testing.assert_array_equal(parts[:,0],0.)
    np.testing.assert_allclose(parts.sum(axis=1),(p.normal+p.prob*p.sizeJ)-(p.normal0+p.prob0*p.sizeJ0),rtol=1e-12,atol=1e-14)
    stored=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv');assert stored.channel.tolist()==['normal','prob','sizeJ']
    np.testing.assert_allclose(stored.mean_abs.to_numpy(),abs(parts).mean(axis=0),rtol=1e-12,atol=1e-14)
    print(n,'CHANNELS: normal exactly zero; probability/size symmetric decomposition PASS',flush=True)


def audit(n,benchmarks=True):
    metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'E','normal','prob','sizeJ','normal0','prob0','sizeJ0','B','gC','gP','gS'))
    core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
    if benchmarks:
        for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
    channels(n)
    pd.DataFrame([value for (period,number),value in BOUNDARIES.items() if number==n]).to_csv(ROOT/f'proverka/NETWORK_BOUNDARIES_{n}.csv',index=False)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='*',type=int,choices=RULES);p.add_argument('--no-benchmarks',action='store_true');args=p.parse_args()
    for n in args.n or RULES:audit(n,not args.no_benchmarks)
