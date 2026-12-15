"""Recompute gradient independently on frozen signals and both sets of coefficients."""
from core609 import *
from pathlib import Path
import pandas as pd
def load(path):return pd.read_csv(path,keep_default_na=False,float_precision='round_trip',dtype={'block':str})
a=load('past609.csv.gz')
b=load('profiles609.csv')
q=load('inputs608.csv.gz').rename(columns={'day':'s'})
c=a[a.active==1].merge(q[['branch','block','s','ticker','Dx','Do','De']],on=['branch','block','s','ticker'],validate='many_to_one')
i=['branch','block','h','ticker']
key=['branch','block','h','rule']
p=b[i+['aN','aS','aJ']].copy()
s=p.copy()
s['ticker']=s.ticker.map(dict(zip(NAMES,np.roll(NAMES,1))))
c=c.merge(p,on=i,validate='many_to_one').merge(s,on=i,validate='many_to_one',suffixes=['','m'])
for source in ['params609.csv','../early_609/params.csv']:
 x=load(source)
 maxima=0.
 for (branch,block,h),par in x.groupby(key[:3]):
  ix=c[(c.branch==branch)&(c.block<block)&(c.h==h)]
  # Only earlier quarters exist in the training archive. External 2016,2018 follow yyyyQ4.
  Z=ix[['Dx','Do','De','aN','aS','aJ','aNm','aSm','aJm']].to_numpy()
  d=ix.s.nunique()
  assert (par.n==len(ix)).all() and (par.dates==d).all()
  if d<22:
   assert not par[['b0','b1','b2']].to_numpy().any()
   continue
  weights=1/ix.groupby('s').z.transform('size').to_numpy()
  for row in par.itertuples():
   X=regressors(Z,row.rule)
   beta=np.array([row.b0,row.b1,row.b2])[:X.shape[1]]
   z=ix.z.to_numpy()
   score=weights*(1-z*np.exp(-np.einsum('ij,j->i',X,beta)))
   gradient=22*beta+np.einsum('ij,i->j',X,score)
   maxima=max(maxima,np.linalg.norm(gradient))
 print(source,maxima)
 assert maxima<=1.e-9
print('PASS')
