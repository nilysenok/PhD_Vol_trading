"""Independent D0, direct circular bootstrap, no executor imports."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy import stats

ROOT=Path(__file__).resolve().parents[6]
OUT=Path(__file__).resolve().parent
DATA=ROOT/'data/regen/gl3v_gibrid'
DOC=ROOT/'docs/plany/gibrid'
SEED=6006
REPS=9999
BLOCK=22


def bootstrap(d,reps=REPS,block=BLOCK):
    d=np.asarray(d,float);T=len(d)
    starts=np.random.Generator(np.random.PCG64(SEED)).integers(0,T,size=(reps,(T+block-1)//block),dtype=np.int64)
    centered=d-d.mean();observed=abs(d.sum());count=0
    # Direct samples, not rolling-block sums or a normal approximation.
    for i in range(0,reps,128):
        indices=((starts[i:i+128,:,None]+np.arange(block))%T).reshape(-1,starts.shape[1]*block)[:,:T]
        sums=centered[indices].sum(axis=1)
        count+=int(np.sum(abs(sums)>=observed-1e-14))
    return count,(1+count)/(1+reps),hashlib.sha256(starts.tobytes()).hexdigest()


def decomposition(d,h):
    d=np.asarray(d,float);T=len(d);c=d-d.mean()
    L=max(h-1,int(4*(T/100)**(2/9)))
    gamma=np.array([np.dot(c[j:],c[:T-j])/T for j in range(L+1)])
    parts=gamma.copy();parts[1:]*=2*(1-np.arange(1,L+1)/(L+1))
    lrv=parts.sum();z=d.mean()/np.sqrt(lrv/T)
    zh=z*np.sqrt((T+1-2*h+h*(h-1)/T)/T)
    total_abs=abs(d).sum()
    return dict(T=T,lag=L,sum_d=d.sum(),mean_d=d.mean(),gamma0=gamma[0],lrv=lrv,dm=z,
        p2=2*stats.norm.sf(abs(z)),dm_hln=zh,p2_hln=2*stats.t.sf(abs(zh),T-1),
        max_abs_share=abs(d).max()/total_abs if total_abs else np.nan,
        positive_dates=int((d>0).sum()),positive_fraction=np.mean(d>0),
        sum_without_largest_positive=d.sum()-max(0,d.max())),gamma,parts


def losses(p,col):
    r=p.rv.to_numpy()/p[col].to_numpy()
    return r-1-np.log(r)


def verify_inputs(rounds):
    rows=[]
    filters=[('date','>=',pd.Timestamp('2017-01-01')),('date','<=',pd.Timestamp('2025-12-31')),('tp','<=',pd.Timestamp('2026-02-03'))]
    cols=['ticker','date','tp','rv','f_harj']
    for h in (1,5,22):
        reference=pd.read_parquet(DATA/f'krug_152/H152_P22_full_h{h}.parquet',columns=cols,filters=filters).sort_values(['ticker','date']).reset_index(drop=True)
        for n in rounds:
            for rule in (('P22',) if n==152 else ('P5','P22','P63')):
                path=DATA/f'krug_{n}/H{n}_{rule}_full_h{h}.parquet'
                p=pd.read_parquet(path,columns=cols,filters=filters).sort_values(['ticker','date']).reset_index(drop=True)
                pd.testing.assert_frame_equal(p,reference,check_exact=True)
                rows.append(dict(round=n,rule=rule,h=h,n=len(p),exact_keys_facts_benchmark=True))
    return pd.DataFrame(rows)


def main(rounds=None):
    suffix='' if rounds is None else '_'+str(rounds[0])
    procedures=((152,('P22',)),(510,('P5','P22','P63'))) if rounds is None else tuple((n,('P5','P22','P63')) for n in rounds)
    verify_inputs([n for n,_ in procedures]).to_csv(OUT/f'INPUTS{suffix}.csv',index=False)
    summary=[];lagrows=[];contributions=[]
    for n,rules in procedures:
        for rule in rules:
            name=f'H{n}_{rule}'
            for h in (1,5,22):
                path=DATA/f'krug_{n}/{name}_full_h{h}.parquet'
                p=pd.read_parquet(path,columns=['ticker','date','tp','rv','f_harj',name],filters=[('date','>=',pd.Timestamp('2017-01-01')),('date','<=',pd.Timestamp('2025-12-31')),('tp','<=',pd.Timestamp('2026-02-03'))])
                assert not p.duplicated(['ticker','date']).any()
                assert p.ticker.nunique()==17 and p.tp.gt(p.date).all() and p.rv.gt(0).all()
                for period in ('full','full_bez2022'):
                    q=p if period=='full' else p[p.date.dt.year.ne(2022)]
                    v=(losses(q,'f_harj')-losses(q,name))/(17*q.groupby('ticker').ticker.transform('size').to_numpy())
                    g=q[['ticker','date']].assign(d=v)
                    bydate=g.groupby('date').d.sum().sort_index();bypaper=g.groupby('ticker').d.sum();byyear=g.groupby(g.date.dt.year).d.sum()
                    s,gamma,parts=decomposition(bydate.to_numpy(),h)
                    count,pboot,sha=bootstrap(bydate.to_numpy())
                    key=dict(round=n,rule=name,h=h,period=period)
                    summary.append(dict(**key,**s,n=len(q),bootstrap_count=count,p_boot=pboot,starts_sha256=sha,
                        positive_years=int((byyear>0).sum()),positive_papers=int((bypaper>0).sum())))
                    lagrows.extend(dict(**key,j=j,gamma=x,contribution=y) for j,(x,y) in enumerate(zip(gamma,parts)))
                    for kind,ser in [('date',bydate),('year',byyear),('ticker',bypaper)]:
                        contributions.extend(dict(**key,kind=kind,key=str(k.date()) if kind=='date' else str(k),d=x) for k,x in ser.items())
                    print('DONE',name,h,period,count,pboot,flush=True)
    for filename,rows in [('SUMMARY',summary),('LAGS',lagrows),('CONTRIBUTIONS',contributions)]:pd.DataFrame(rows).to_csv(OUT/f'{filename}{suffix}.csv',index=False)
    print('Independent D0 calculation complete',flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--round',type=int,choices=(511,512,513,516));args=parser.parse_args()
    main(None if args.round is None else (args.round,))
