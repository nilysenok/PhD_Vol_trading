"""Reconstruct strict medians, prior dates and assignment counts from immutable exports."""
from score595 import *
from fractions import Fraction
from statistics import median
raw=load(D/'raw595.csv.gz')
paths=load(D/'paths595.csv.gz')
prior=load(D/'prior595.csv.gz')
counts=load(D/'counts595.csv')
params=load(D/'params595.csv')
assert raw[['branch','ticker','day']].equals(paths[['branch','ticker','day']])
for (br,tick),g in raw.groupby(['branch','ticker']):
 for j in range(6):
  values=[]
  for r in g.itertuples():
   if r.bad or not getattr(r,'den'+str(j)) or not getattr(r,'den'+str(j^1)):values.append(None)
   else:values.append(Fraction(int(getattr(r,'num'+str(j))),int(getattr(r,'den'+str(j)))))
  b=[-1 if i<6 or None in values[i-6:i] else int(values[i-1]>median(values[i-6:i-1])) for i in range(len(values))]
  np.testing.assert_array_equal(paths.loc[g.index,'b'+str(j)].values,b)
print('six exact sorted median controls',6*len(raw))
assert prior[['r','Z']].isna().all(axis=1).equals((prior.ticker=='IRAO')&(prior.day=='2015-01-20'))
assert np.array_equal(pd.to_datetime(prior.day).dt.to_period('Q').astype(str),prior.block)
assert not prior.duplicated(['branch','ticker','day']).any()
np.testing.assert_allclose(np.exp(prior.a+prior.V/2),prior.F,rtol=1e-14)
nov=prior.merge(paths,on=['branch','ticker','day'],validate='one_to_one')
bags={(b,t):q for (b,t),q in nov.groupby(['branch','ticker'])}
axes={(b,t):q for (b,t),q in paths.groupby(['branch','ticker'])}
events=counts.set_index(['branch','ticker','block','rule','h'])
for (br,t,blk,signal),g in params.groupby(['branch','ticker','block','signal']):
 c=pd.Period(blk)
 lo=str(c.start_time.date());hi=str(c.end_time.date())
 data=bags[br,t];s=SIG.index(signal)*2
 m,d='b'+str(s),'b'+str(s+1)
 valid=data[(data.day<lo)&data.Z.notna()&(data[m]>=0)]
 assert (valid[d]>=0).all()
 if len(valid):assert pd.Period(valid.block.max(),freq='Q').end_time<c.start_time
 p=g.set_index('group')
 for k,x in p.iterrows():
  sample=valid if k=='F' else valid[valid[m if k[0]=='M' else d]==int(k[1])]
  n=len(sample);assert n==x.n
  expected=fsum(sample.Z)
  assert expected==x.sumz
  # Fully rational bound classification of the stored binary64 moments.
  nz=22 if k!='F' else 44
  assert (22*(nz+Fraction(expected))<n+nz)==bool(x.floor)
 assert p.ready.nunique()==1 and bool(p.ready.iloc[0])==(p.n.min()>=22)
 whole=axes[br,t]
 live=whole[(whole.day>=lo)&(whole.day<=hi)&(whole[m]>=0)&~((whole.ticker=='IRAO')&(whole.day=='2015-01-20'))]
 for suffix,col,prefix in [('',m,'M'),('D',d,'D'),('F',m,'F')]:
  active=0
  if p.ready.iloc[0]:
   active=sum(p.loc['F' if prefix=='F' else prefix+str(x),'shape']!=1 for x in live[col])
  assert all(events.loc[(br,t,blk,signal+suffix,h),'updates']==active for h in H)
print('chronology, strict sizes, assignments incl. last day and precise floor PASS',len(params))
print('bounds',params.floor.sum(),'ready',params.ready.sum(),'nearest',abs(params.t-1/22).min())
