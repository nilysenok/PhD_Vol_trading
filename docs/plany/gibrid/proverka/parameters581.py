"""Independent K584: source loads, actual date measure, stationarity and cold tasks."""
import argparse
import numpy as np
import pandas as pd
import krug581 as m
import solver581 as s
from compare581 import read,COEFF,coef

def inspect(final):
 m.EARLY_APPROVED=not final;m.FINAL_APPROVED=final
 report=read(m.ROOT/('deep_581' if final else 'early_581')/'COEF.csv');assert report.cut.nunique()==(45 if final else 13)
 p=m.final_history('extended')[1] if final else m.pairs(m.read_raw('2018-12-31'))
 loads=p.attrs['loadings'];zload={t:v['z'] for t,v in loads.items()};records=[];weightrecords=[]
 for cut,part in report.groupby('cut'):
  cut=pd.Timestamp(cut);model=m.fit(p,cut)
  assert len(part)==len(m.TICKERS)*len(m.H)*len(m.K)*3
  if not final:
   short=m.fit(p[p.tp<cut].copy(),cut)
   altered=p.copy();altered.loc[altered.tp>=cut,['rv','target_jump']]=999999.
   changed=m.fit(altered,cut)
   for key,job in model[1].items():
    for key2,co in job['co'].items():
     for other in (short,changed):np.testing.assert_array_equal(co['beta'],other[1][key]['co'][key2]['beta'])
  # Reconstruct the row-level date measure after the fixed active task set.
  mature=m.previous.mature(p,cut);pack={}
  for key,job in model[1].items():
   if not job['co']:continue
   h,t=key;v=mature[mature.h.eq(h)&mature.ticker.eq(t)]
   mask=np.isfinite(v[['x5','t5']].to_numpy(dtype=float)).all(1)&v.N1.ge(2)&v.N2.ge(2)
   learn=v[mask].copy();learn.B=learn.B*job['level'];pack[key]=learn
  keys,W,A,rows=m.weighted_moments(pack)
  if keys:
   byday=rows.groupby('tp').weight.sum()
   np.testing.assert_allclose(byday,1.,rtol=0,atol=1e-15)
   byname=rows.groupby(['tp','ticker']).weight.sum()
   counts=rows.groupby('tp').ticker.nunique()
   expected=np.array([1/counts.loc[day] for day,t in byname.index])
   np.testing.assert_allclose(byname.to_numpy(),expected,rtol=0,atol=1e-15)
   weightrecords.append(dict(cut=str(cut.date()),tasks=len(keys),rows=len(rows),days=rows.tp.nunique(),max_day_error=float(abs(byday-1).max())))
  source=part.set_index(['h','ticker','k','model'])
  for mode in ('T','V','P5','P22','P63'):
   if not keys:continue
   k=5 if mode in ('T','V') else int(mode[1:]);name=mode if mode in ('T','V') else 'P'
   theta=np.array([source.loc[(h,t,k,name),'b10'] for h,t in keys]);B=s.basis(keys,zload,mode)
   L=s.curvature(keys) if mode=='P63' else np.empty((0,len(keys)));Q=np.eye(len(keys))+s.gram(L,L)
   p1=W[:,1]/W.sum(1);g,_,_,_=s.differential(theta,W,A,p1,Q)
   norm=np.linalg.norm(s.mv(B.T,g));distance=np.linalg.norm(theta-s.mv(B,s.mv(B.T,theta)))
   assert norm<=1e-11,(cut,mode,norm)
   assert distance<=1e-12,(cut,mode,distance)
   records.append(dict(cut=str(cut.date()),mode=mode,active_tasks=len(keys),rank=B.shape[1],norm=norm,distance=distance))
  for row in part.itertuples():
   key=row.h,row.ticker;job=model[1].get(key);active=job is not None and (row.k,row.model) in job['co']
   assert row.active==active and row.n==model[2][key]
   assert row.eligible==(0 if job is None else job['eligible'])
   beta=np.array([getattr(row,'b'+str(i)) for i in range(17)])
   if not active:assert np.isnan(beta).all();continue
   own=job['co'][row.k,row.model]['beta'];assert np.isnan(beta[11:]).all()
   assert np.isfinite(beta[:11]).all() and (abs(beta[:11]-own)<=1e-14+1e-12*abs(beta[:11])).all()
   np.testing.assert_array_equal(beta[:2],[loads[row.ticker]['N'],loads[row.ticker]['total']])
   j=keys.index(key);np.testing.assert_allclose(beta[3:7],np.r_[W[j],A[j]],rtol=1e-12,atol=1e-14)
   assert 0<beta[7]<1 and (beta[8:10]>0).all() and row.prior==row.residual==0
  print('KKT581',cut.date(),len(keys),flush=True)
 out=m.ROOT/'proverka';suffix='' if final else '_EARLY'
 pd.DataFrame(records).to_csv(out/f'KKT{suffix}_581.csv',index=False,mode='x')
 pd.DataFrame(weightrecords).to_csv(out/f'WEIGHTS{suffix}_581.csv',index=False,mode='x')
 print('PASS exact load counts, active support, weights, constraints, KKT',len(records),'systems','maxnorm',pd.DataFrame(records).norm.max(),flush=True)
 if final:coef(out/'COEF_581.csv')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--final-approved',action='store_true');inspect(p.parse_args().final_approved)
