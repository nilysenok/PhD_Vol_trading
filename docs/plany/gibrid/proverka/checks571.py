"""K574: real early-only prefix, support and first-order certificate audits."""
import argparse
import hashlib
import numpy as np
import pandas as pd
import krug571 as m
from compare571 import read,COEFF

def kkt(c,name,row):
    v=np.array([getattr(row,'b'+str(i)) for i in range(17)])
    b=v[:len(c['beta'])]
    assert np.isfinite(b).all() and np.isnan(v[len(b):]).all()
    assert row.prior==c['prior']==0.
    if name=='V':
        assert len(b)==0 and row.residual==0
        return dict(error=0.,rank=0,live=False,orthogonality=0.)
    W=c['Z'];x=c['x'];q=x-m.ax(W,b[:-1])
    orth=np.linalg.norm(m.ax(W.T,q))
    assert orth<=1e-9*max(1.,np.linalg.norm(W)*np.linalg.norm(x))
    assert np.linalg.norm(b[:-1]-m.ax(c['V'].T,m.ax(c['V'],b[:-1])))<=1e-10*max(1.,np.linalg.norm(b[:-1]))
    assert -1<=b[-1]<=1
    if c['live']:
        gradient,curvature=m.slope(q,c['r'],b[-1],0.)
        error=abs(b[-1]-np.clip(b[-1]-gradient/curvature,-1,1))
    else:
        assert b[-1]==0.;error=0.
    assert row.residual<=1e-10 and error<=1e-10
    return dict(error=error,rank=len(c['V']),live=c['live'],orthogonality=orth)

def inspect_early():
    m.EARLY_APPROVED=True
    raw16=m.read_raw('2016-12-31');p16=m.pairs(raw16)
    frames={t:d.copy() for t,d in m.STATES[id(raw16)].items()}
    raw18=m.read_raw('2018-12-31');p18=m.pairs(raw18)
    physical=[]
    for t,d in frames.items():
        other=m.STATES[id(raw18)][t].loc[d.index]
        pd.testing.assert_frame_equal(d,other,check_exact=True)
        physical.append(dict(ticker=t,dates=len(d),finite=int(np.isfinite(d).sum().sum())))
    key=['ticker','date','tp','h']
    a=p16.set_index(key).sort_index();b=p18.set_index(key).sort_index().reindex(a.index)
    for col in ['B','target_jump']+list(m.COLS):
        np.testing.assert_array_equal(a[col],b[col])
    print('PHYSICAL prefix PASS',len(a),len(physical),'stocks',flush=True)
    # Full data objects compared with physically removed future targets.
    cut=pd.Timestamp('2016-01-01');full=m.fit(p18,cut)
    crop=m.fit(p18[p18.tp<cut].copy(),cut)
    altered=p18.copy();future=altered.tp>=cut
    altered.loc[future,['rv','target_jump']]=999999.
    changed=m.fit(altered,cut)
    for key,job in full[1].items():
        for name,c in job['co'].items():
            for other in (crop,changed):np.testing.assert_array_equal(c['beta'],other[1][key]['co'][name]['beta'])
    print('FUTURE target mutation/physical maturity PASS',flush=True)
    report=read(m.ROOT/'early_571/COEF.csv');assert report.cut.nunique()==13
    assert not report.duplicated(COEFF).any()
    records=[];support=[]
    for cut,part in report.groupby('cut'):
        cut=pd.Timestamp(cut);model=m.fit(p18,cut)
        assert len(part)==len(m.TICKERS)*len(m.H)*len(m.K)*3
        for row in part.itertuples():
            key=row.h,row.ticker;job=model[1].get(key);k=row.k
            assert row.n==model[2][key]
            eligible=0 if job is None else job['available'][k]
            active=job is not None and (k,row.model) in job['co']
            assert row.eligible==eligible and row.active==active
            rec=dict(cut=str(cut.date()),h=row.h,ticker=row.ticker,k=k,model=row.model,active=active,eligible=eligible)
            if active:rec.update(kkt(job['co'][k,row.model],row.model,row))
            else:assert np.isnan([getattr(row,'b'+str(j)) for j in range(17)]).all()
            records.append(rec)
        print('KKT/support',cut.date(),len(records),flush=True)
    out=m.ROOT/'proverka'
    pd.DataFrame(physical).to_csv(out/'PHYSICAL_571.csv',index=False,mode='x')
    pd.DataFrame(records).to_csv(out/'KKT_EARLY_571.csv',index=False,mode='x')
    t=pd.DataFrame(records)
    print('PASS',len(t),'models',int(t.active.sum()),'active','maxKKT',t.error.max(),'maxorth',t.orthogonality.max(),flush=True)

if __name__=='__main__':inspect_early()
