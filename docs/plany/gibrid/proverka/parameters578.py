"""Independent K581 support, cell counts, chronology and common controls."""
import argparse
import numpy as np
import pandas as pd
import krug578 as m
from compare578 import read,COEFF,coef

def inspect(final):
 m.EARLY_APPROVED=not final;m.FINAL_APPROVED=final
 folder='deep_578' if final else 'early_578'
 report=read(m.ROOT/folder/'COEF.csv');assert report.cut.nunique()==(45 if final else 13)
 p=m.final_history('extended')[1] if final else m.pairs(m.read_raw('2018-12-31'))
 records=[]
 for cut,part in report.groupby('cut'):
  cut=pd.Timestamp(cut);model=m.fit(p,cut)
  assert len(part)==len(m.TICKERS)*len(m.H)*len(m.K)*3
  if not final:
   short=m.fit(p[p.tp<cut].copy(),cut)
   altered=p.copy();future=altered.tp>=cut;altered.loc[future,['rv','target_jump']]=999999.
   changed=m.fit(altered,cut)
   for key,job in model[1].items():
    for key2,co in job['co'].items():
     for other in (short,changed):np.testing.assert_array_equal(co['beta'],other[1][key]['co'][key2]['beta'])
  for key,job in model[1].items():
   if (5,'P') not in job['co']:continue
   for name in ('T','V'):
    for k in (22,63):
     np.testing.assert_array_equal(job['co'][5,name]['values'],job['co'][k,name]['values'])
     assert job['co'][5,name]['mean']==job['co'][k,name]['mean']
     if name=='T':np.testing.assert_array_equal(job['co'][5,name]['counts'],job['co'][k,name]['counts'])
  for row in part.itertuples():
   job=model[1].get((row.h,row.ticker));key=row.k,row.model
   active=job is not None and key in job['co']
   assert row.active==active and row.n==model[2][row.h,row.ticker]
   assert row.eligible==(0 if job is None else job['eligible'])
   rec=dict(cut=str(cut.date()),h=row.h,ticker=row.ticker,k=row.k,model=row.model,active=active,eligible=row.eligible)
   if active:
    c=job['co'][key];beta=np.array([getattr(row,'b'+str(i)) for i in range(17)])
    assert np.isfinite(beta[:6]).all() and np.isnan(beta[6:]).all() and row.prior==row.residual==0
    own=c['beta'];assert (abs(beta[:6]-own)<=1e-14+1e-12*abs(beta[:6])).all()
    np.testing.assert_array_equal(beta[:2],own[:2]);assert beta[:2].sum()==job['eligible']
    assert (beta[3:5]>0).all()
    assert abs(beta[5]-(beta[4]-beta[3]))<=1e-14+1e-12*abs(beta[5])
    rec.update(maxdiff=float(abs(beta[:6]-own).max()),n0=int(beta[0]),n1=int(beta[1]),mean=beta[2],f0=beta[3],f1=beta[4])
   else:assert np.isnan([getattr(row,'b'+str(i)) for i in range(17)]).all()
   records.append(rec)
  print('PARAMETERS578',cut.date(),len(records),flush=True)
 t=pd.DataFrame(records);name='PARAMETERS_578.csv' if final else 'PARAMETERS_EARLY_578.csv'
 t.to_csv(m.ROOT/'proverka'/name,index=False,mode='x')
 print('PASS all support/counts/positive multipliers/shared T,V',len(t),'active',t.active.sum(),'maxdiff',t.maxdiff.max(),flush=True)
 if final:coef(m.ROOT/'proverka/COEF_578.csv')
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--final-approved',action='store_true');inspect(parser.parse_args().final_approved)
