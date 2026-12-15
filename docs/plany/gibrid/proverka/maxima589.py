"""Explicitly retain both K592 max_p readings; no new model comparison."""
import numpy as np,pandas as pd
import krug589 as a

def main():
 a.EARLY_APPROVED=True;rows=[]
 for branch,year in [('full',2016),('T2019',2018)]:
  raw=a.read_raw(f'{year}-12-31');p=a.pairs(raw);model=a.source_fit(p,pd.Timestamp(year,1,1))
  for h in a.H:
   q=p[p.date.dt.year.eq(year)&p.tp.dt.year.eq(year)&p.B.gt(0)&p.rv.ge(0)&p.h.eq(h)]
   P,D,I,T,V,ok,arg=a.source_predict(q,model,True)
   for name in a.TICKERS:
    for j,k in enumerate(a.K):
     good=q.ticker.eq(name).to_numpy()&ok[:,j]
     rows.append(dict(branch=branch,h=h,ticker=name,k=k,max_p=float(np.max(abs(arg[good,j,0]),initial=0))))
 key=['branch','h','ticker','k'];src=pd.DataFrame(rows).set_index(key).sort_index()
 old=pd.read_csv(a.OUT/'diagnostics.csv',float_precision='round_trip').set_index(key).sort_index();old['max_p_after_trust']=old.max_p
 old['max_p']=src.max_p
 primary=pd.read_csv(a.ROOT/'early_589/diagnostics.csv',float_precision='round_trip').set_index(key).sort_index()
 np.testing.assert_allclose(old.max_p,primary.max_p,rtol=1e-12,atol=1e-14)
 old.reset_index().to_csv(a.OUT/'diagnostics_source_max.csv',index=False,mode='x')
 src.to_csv(a.ROOT/'proverka/MAXIMA_SOURCE_589.csv')
 print('PASS source max_p reconstructed independently',len(src),'rows; original post-trust max kept in own auxiliary column and initial file',flush=True)
if __name__=='__main__':main()
