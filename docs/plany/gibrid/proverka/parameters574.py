"""Independent K577 parameter and chronology audit. No author code."""
import argparse
import numpy as np
import pandas as pd
import krug574 as m
from compare574 import read,COEFF,coef

def inspect(final):
 m.EARLY_APPROVED=not final;m.FINAL_APPROVED=final
 folder='deep_574' if final else 'early_574'
 report=read(m.ROOT/folder/'COEF.csv');assert report.cut.nunique()==(45 if final else 13)
 p=m.final_history('extended')[1] if final else m.pairs(m.read_raw('2018-12-31'))
 records=[]
 for cut,part in report.groupby('cut'):
  cut=pd.Timestamp(cut);model=m.fit(p,cut)
  assert len(part)==len(m.TICKERS)*len(m.H)*len(m.K)*3
  if not final:
   short=m.fit(p[p.tp<cut].copy(),cut)
   altered=p.copy();future=altered.tp>=cut
   altered.loc[future,['rv','target_jump']]=999999.
   changed=m.fit(altered,cut)
   for key,job in model[1].items():
    for key2,co in job['co'].items():
     for other in (short,changed):np.testing.assert_array_equal(co['beta'],other[1][key]['co'][key2]['beta'])
  for row in part.itertuples():
   job=model[1].get((row.h,row.ticker));key=row.k,row.model
   active=job is not None and key in job['co']
   assert row.active==active and row.n==model[2][row.h,row.ticker]
   assert row.eligible==(0 if not active else job['n'])
   rec=dict(cut=str(cut.date()),h=row.h,ticker=row.ticker,k=row.k,model=row.model,active=active)
   if active:
    c=job['co'][key];beta=np.array([getattr(row,'b'+str(i)) for i in range(17)])
    assert np.isfinite(beta).all() and row.prior==row.residual==0
    own=c['beta'];limit=1e-14+1e-12*abs(beta)
    assert (abs(beta-own)<=limit).all()
    np.testing.assert_array_equal(beta[1:5],own[1:5])
    assert beta[0]==(0 if row.model=='T' else c['U'])
    assert beta[6]>=0 and beta[6]<=1 and ((beta[8:10]>=0)&(beta[8:10]<=1)).all()
    assert (beta[14:16]>0).all()
    assert abs(beta[16]-(beta[15]-beta[14]))<=1e-14+1e-12*abs(beta[16])
    rec.update(maxdiff=float(abs(beta-own).max()),threshold=beta[0],n=job['n'],events=int(beta[3]+beta[4]))
   else:assert np.isnan([getattr(row,'b'+str(i)) for i in range(17)]).all()
   records.append(rec)
  print('PARAMETERS574',cut.date(),len(records),flush=True)
 t=pd.DataFrame(records);name='PARAMETERS_574.csv' if final else 'PARAMETERS_EARLY_574.csv'
 t.to_csv(m.ROOT/'proverka'/name,index=False,mode='x')
 print('PASS parameter thresholds/support/probabilities/all 17 fields',len(t),'active',t.active.sum(),'maxdiff',t.maxdiff.max(),flush=True)
 if final:coef(m.ROOT/'proverka/COEF_574.csv')
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--final-approved',action='store_true');inspect(parser.parse_args().final_approved)
