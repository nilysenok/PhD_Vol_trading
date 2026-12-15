"""Independent K585 support, cell counts, chronology and common controls."""
import argparse
import numpy as np
import pandas as pd
import krug582 as m
from compare582 import read,COEFF,coef

def inspect(final):
 m.EARLY_APPROVED=not final;m.FINAL_APPROVED=final
 folder='deep_582' if final else 'early_582'
 assert (m.ROOT/folder/'COEF.csv').read_bytes()==(m.ROOT/folder.replace('582','579')/'COEF.csv').read_bytes()
 assert (m.ROOT/folder/'COEF.csv').read_bytes()==(m.ROOT/folder.replace('582','580')/'COEF.csv').read_bytes()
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
     if name=='T':pass  # cell counts depend on x{k}, while T's four levels are common
  for row in part.itertuples():
   job=model[1].get((row.h,row.ticker));key=row.k,row.model
   active=job is not None and key in job['co']
   assert row.active==active and row.n==model[2][row.h,row.ticker]
   assert row.eligible==(0 if job is None else job['eligible'])
   rec=dict(cut=str(cut.date()),h=row.h,ticker=row.ticker,k=row.k,model=row.model,active=active,eligible=row.eligible)
   if active:
    c=job['co'][key];beta=np.array([getattr(row,'b'+str(i)) for i in range(17)])
    assert np.isfinite(beta[:10]).all() and np.isnan(beta[10:]).all() and row.prior==row.residual==0
    own=c['beta'];assert (abs(beta[:10]-own)<=1e-14+1e-12*abs(beta[:10])).all()
    np.testing.assert_array_equal(beta[:4],own[:4]);assert beta[:4].sum()==job['eligible']
    assert (beta[5:9]>0).all()
    if row.model=='P':
     for t in (0,1):
      counts=beta[2*t:2*t+2];vals=beta[5+2*t:7+2*t];parent=job['co'][row.k,'T']['values'][2*t]
      if sum(counts):assert abs(np.dot(counts,vals)/sum(counts)-parent)<=1e-14+1e-12*abs(parent)
      if min(counts)==0:
       np.testing.assert_array_equal(own[5+2*t:7+2*t],job['co'][row.k,'T']['values'][2*t:2*t+2])
       reportedT=part.loc[part.h.eq(row.h)&part.ticker.eq(row.ticker)&part.k.eq(row.k)&part.model.eq('T')].iloc[0]
       np.testing.assert_array_equal(vals,reportedT[[f'b{j}' for j in range(5+2*t,7+2*t)]].to_numpy(float))
    assert abs(beta[9]-.5*((beta[6]-beta[5])+(beta[8]-beta[7])))<=1e-14+1e-12*abs(beta[9])
    rec.update(maxdiff=float(abs(beta[:10]-own).max()),n00=int(beta[0]),n01=int(beta[1]),n10=int(beta[2]),n11=int(beta[3]),mean=beta[4],f00=beta[5],f01=beta[6],f10=beta[7],f11=beta[8])
   else:assert np.isnan([getattr(row,'b'+str(i)) for i in range(17)]).all()
   records.append(rec)
  print('PARAMETERS582',cut.date(),len(records),flush=True)
 t=pd.DataFrame(records);name='PARAMETERS_582.csv' if final else 'PARAMETERS_EARLY_582.csv'
 t.to_csv(m.ROOT/'proverka'/name,index=False,mode='x')
 print('PASS all support/counts/positive multipliers/shared T,V',len(t),'active',t.active.sum(),'maxdiff',t.maxdiff.max(),flush=True)
 if final:coef(m.ROOT/'proverka/COEF_582.csv')
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--final-approved',action='store_true');inspect(parser.parse_args().final_approved)
