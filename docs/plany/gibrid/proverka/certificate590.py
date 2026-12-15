"""Exact rational OLS certificates for frozen own and primary inactive inputs."""
from fractions import Fraction
from decimal import Decimal,localcontext
import numpy as np,pandas as pd
import krug590 as m

def exact_fit(W,x,keep):
 A=[[Fraction.from_float(v) for v in row] for row in W[:,keep]];b=[Fraction.from_float(v) for v in x];n=len(keep)
 aug=[[sum(row[i]*row[j] for row in A) for j in range(n)]+[sum(row[i]*y for row,y in zip(A,b))] for i in range(n)]
 for j in range(n):
  pivot=next(i for i in range(j,n) if aug[i][j]);aug[j],aug[pivot]=aug[pivot],aug[j];v=aug[j][j];aug[j]=[z/v for z in aug[j]]
  for i in range(n):
   if i!=j:
    v=aug[i][j];aug[i]=[a-v*b for a,b in zip(aug[i],aug[j])]
 out=[Fraction(0)]*4
 for i,j in enumerate(keep):out[j]=aug[i][-1]
 return out

def run():
 own=pd.read_csv(m.ROOT/'proverka/OLS_INPUT_590.csv',float_precision='round_trip')
 primary=pd.read_csv(m.ROOT/'g006/knowledge/INACTIVE590.csv',float_precision='round_trip')
 primary['w0']=1.;primary['w1']=primary.total_up;primary['w3']=np.log(primary['T']/primary.early22)
 results=[]
 for label,p in [('own',own),('primary',primary)]:
  W=p[m.WCOL].to_numpy(float);x=p.x.to_numpy(float);fit=m.projection(W,x);exact=exact_fit(W,x,fit['keep'])
  values=np.array([float(v) for v in exact]);assert not fit['ready']
  if label=='primary':assert len(np.unique(x))==1 and values[0]==x[0] and np.array_equal(values[1:],np.zeros(3))
  assert (abs(fit['gamma']-values)<=1e-14+1e-12*abs(values)).all()
  with localcontext() as c:
   c.prec=80
   for j,v in enumerate(exact):results.append(dict(input=label,column=f'g{j}',fraction=str(v),decimal=str(Decimal(v.numerator)/Decimal(v.denominator)),svd=fit['gamma'][j],ready=0,constant_x=len(np.unique(x))==1))
  print(label,'x_hex',[float(v).hex() for v in x],'mask',fit['mask'],'ready',fit['ready'],'exact',repr(values),flush=True)
 pd.DataFrame(results).to_csv(m.ROOT/'proverka/OLS_CERTIFICATE_590.csv',index=False,mode='x')
 print('PASS both exact input certificates; strict cross-input g2 discrepancy remains recorded, output inactive',flush=True)
if __name__=='__main__':run()
