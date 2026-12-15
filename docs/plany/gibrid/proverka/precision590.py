"""Independent exact certificate for the registered early inactive OLS discrepancy."""
from fractions import Fraction
import numpy as np,pandas as pd
import krug590 as m

def run():
 m.source.EARLY_APPROVED=True
 raw=m.source.read_raw('2016-12-31');pairs=m.source.pairs(raw)
 cut=pd.Timestamp('2015-04-01');q=raw.loc[raw.ticker.eq('LKOH')&raw.date.ge('2015-01-01')&raw.date.lt(cut),['ticker','date']].assign(h=22)
 q=m.source.append(m.source.STATES[id(raw)],m.source.clock.old.control.features(raw,q));q=q[q.B.gt(0)]
 model=m.source.fit(pairs,pd.Timestamp('2015-01-01'));P,T=m.source_values(q,model);rows=m.encoded(q,P,T);rows=rows[rows.k.eq(63)&rows.active]
 W=rows[m.WCOL].to_numpy(float);x=rows.x.to_numpy(float);fit=m.projection(W,x);keep=fit['keep']
 path=m.ROOT/'proverka/OLS_INPUT_590.csv'
 if path.exists():pd.testing.assert_frame_equal(rows.reset_index(drop=True),pd.read_csv(path,float_precision='round_trip').assign(date=lambda z:pd.to_datetime(z.date)),check_dtype=False)
 else:rows.to_csv(path,index=False,mode='x')
 assert len(rows)==3 and fit['ready']==False
 A=[[Fraction.from_float(v) for v in row] for row in W[:,keep]];rhs=[Fraction.from_float(v) for v in x]
 n=len(keep);normal=[[sum(row[i]*row[j] for row in A) for j in range(n)] for i in range(n)];target=[sum(row[i]*y for row,y in zip(A,rhs)) for i in range(n)];augmented=[row+[y] for row,y in zip(normal,target)]
 for j in range(n):
  pivot=next(i for i in range(j,n) if augmented[i][j]);augmented[j],augmented[pivot]=augmented[pivot],augmented[j];v=augmented[j][j];augmented[j]=[z/v for z in augmented[j]]
  for i in range(n):
   if i!=j:
    v=augmented[i][j];augmented[i]=[a-v*b for a,b in zip(augmented[i],augmented[j])]
 exact=np.zeros(4)
 for j,col in enumerate(keep):exact[col]=float(augmented[j][-1])
 shifted=np.zeros(4);shifted[keep]=np.linalg.lstsq(W[:,keep],x-x[0],rcond=None)[0];shifted[0]+=x[0]
 print('rows',rows[['ticker','date','h','k','x']].to_string(index=False),flush=True)
 print('x_constant_binary64',len(np.unique(x))==1,'mask',fit['mask'],'ready',fit['ready'],flush=True)
 print('raw_lstsq',repr(fit['gamma']),'exact_binary_input',repr(exact),'offset_lstsq',repr(shifted),flush=True)
 ref=pd.read_csv(m.ROOT/'early_590/PROJ.csv',float_precision='round_trip');ref=ref[ref.cut.eq('2015-04-01')&ref.h.eq(22)&ref.k.eq(63)&ref.ticker.eq('LKOH')].iloc[0];reported=ref[[f'g{j}' for j in range(4)]].to_numpy(float)
 print('reported',repr(reported),'exact_difference',repr(abs(reported-exact)),flush=True)
 assert len(np.unique(x))==1
 assert exact[0]==x[0] and np.array_equal(exact[1:],np.zeros(3))
 assert (abs(reported-exact)<=1e-14+1e-12*abs(reported)).all()
 print('PASS analytic constant-response OLS certificate, historical gamma is unready; strict primary g2 discrepancy preserved',flush=True)
if __name__=='__main__':run()
