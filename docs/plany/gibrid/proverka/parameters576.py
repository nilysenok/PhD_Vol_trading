"""Independent K579: all moments, support, constraints and physical chronology."""
import argparse
import numpy as np
import pandas as pd
import krug576 as m
from compare576 import read,COEFF,coef

def inspect(final):
 m.EARLY_APPROVED=not final;m.FINAL_APPROVED=final
 folder='deep_576' if final else 'early_576'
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
  for row in part.itertuples():
   job=model[1].get((row.h,row.ticker));key=row.k,row.model
   active=job is not None and key in job['co']
   assert row.active==active and row.n==model[2][row.h,row.ticker]
   assert row.eligible==(0 if job is None else job['eligible'])
   rec=dict(cut=str(cut.date()),h=row.h,ticker=row.ticker,k=row.k,model=row.model,active=active)
   if active:
    c=job['co'][key];beta=np.array([getattr(row,'b'+str(i)) for i in range(17)])
    assert np.isfinite(beta).all() and row.prior==row.residual==0
    own=c['beta'];assert (abs(beta-own)<=1e-14+1e-12*abs(beta)).all()
    np.testing.assert_array_equal(beta[:2],own[:2]);assert beta[:2].sum()==job['eligible']
    assert abs(beta[8]-sum(beta[5:8]))<=1e-11*max(1.,max(abs(beta[5:9])))
    assert 0<beta[13]<=1 and (beta[14:16]>0).all()
    assert abs(beta[16]-(beta[15]-beta[14]))<=1e-14+1e-12*abs(beta[16])
    mean=beta[4]
    if mean>0:
     assert abs(np.dot(beta[:2],beta[14:16])/sum(beta[:2])-mean)<=1e-11*max(1.,mean)
     if row.model=='P':assert (beta[14:16]>=mean/2-1e-14).all()
    else:np.testing.assert_array_equal(beta[14:16],[1.,1.])
    if row.model!='P':assert beta[13]==1
    rec.update(maxdiff=float(abs(beta-own).max()),identity_error=c['identity_error'],lam=beta[13],max_change=float(max(abs((1-beta[13])*beta[11:13]))))
   else:assert np.isnan([getattr(row,'b'+str(i)) for i in range(17)]).all()
   records.append(rec)
  print('PARAMETERS576',cut.date(),len(records),flush=True)
 t=pd.DataFrame(records);name='PARAMETERS_576.csv' if final else 'PARAMETERS_EARLY_576.csv'
 t.to_csv(m.ROOT/'proverka'/name,index=False,mode='x')
 print('PASS all moments/support/constraints',len(t),'active',t.active.sum(),'maxdiff',t.maxdiff.max(),'max algebra error',t.identity_error.max(),flush=True)
 if final:coef(m.ROOT/'proverka/COEF_576.csv')
 else:
  a=t[t.cut.isin(['2016-01-01','2018-01-01'])&t.h.eq(22)&t.model.eq('P')]
  out=a.groupby('k').agg(limited=('lam',lambda x:int((x<1).sum())),max_change=('max_change','max'),n=('lam','size')).reset_index()
  out.to_csv(m.ROOT/'proverka/CAPS_EARLY_576.csv',index=False,mode='x');print(out.to_string(index=False),flush=True)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--final-approved',action='store_true');inspect(parser.parse_args().final_approved)
