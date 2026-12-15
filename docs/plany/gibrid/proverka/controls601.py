"""Re-derive personal lags with dataframe shifts; identify exact ties from SHA."""
from score601 import *
hist=load(D/'inputs601.csv.gz')
states=load(D/'dates601.csv.gz')
support=load(D/'support601.csv')
frozen=load(D/'freeze601.csv')
assert not hist.duplicated(['branch','block','v','ticker','h']).any()
counts=0;nonaligned=0;zeros=0;retained=0;start=0.
for year,branch in [(2016,'full'),(2018,'T2019')]:
 data=read(year);data['block']=data.date.dt.to_period('Q').astype(str)
 data=data[(data.block>='2014Q4')&(data.date.dt.year<year)].copy()
 data['v']=data.date.dt.strftime('%Y-%m-%d')
 for h in H:
  data['s']=data.groupby(['block','ticker']).v.shift(h)
  a=data.dropna(subset=['s','rv'])
  a=a[(a.rv>=0)&~((a.ticker=='IRAO')&(a.v=='2015-01-20'))]
  a=a[a.groupby('v').ticker.transform('size')==17]
  b=hist[(hist.branch==branch)&(hist.h==h)]
  m=a.merge(b,on=['ticker','block','v','s'],validate='one_to_one')
  assert len(m)==len(b)==len(a)
  np.testing.assert_array_equal(m.rv/m.xp,m.r)
  joined=m.merge(states.rename(columns={'day':'s'}),on=['branch','block','ticker','s'],validate='one_to_one')
  assert len(joined)==len(m) and (joined.state_x==joined.state_y).all()
  counts+=len(m);zeros+=(m.r==0).sum();retained+=((m.ticker=='IRAO')&(m.s=='2015-01-20')).sum()
  nonaligned+=(m.groupby('v').s.nunique()>1).sum()
  e=frozen[(frozen.branch==branch)&(frozen.h==h)].pivot(index='block',columns='rule',values='sha256')
  f=e[e.index.str.contains('Q')]
  s=support[(support.branch==branch)&(support.h==h)].set_index('block').reindex(f.index)
  assert (s.active==(s.n0.ge(22)&s.n1.ge(22))).all()
  for row in s.itertuples():
   q=pd.Period(row.Index,freq='Q')
   assert row.n0==b[b.block==str(q-2)].v.nunique() and row.n1==b[b.block==str(q-1)].v.nunique()
  for key,controls in [('R',['F','R0','C','T']),('D',['R','C','DM','D0']),('S',['R','H','S0','L'])]:
   distinct=f[controls+['B','XP']].ne(f[key],axis=0).all(axis=1)
   ok=int(distinct.sum())
   print(year,h,key,'active pairs',s.active.sum(),'no exact ties',ok,'need',.75*len(f),'possible',ok>=.75*len(f))
   if key=='R':assert (distinct==(s.lam>0)).all()
   if key=='S':assert (distinct==(s.slam>0)).all()
print('PASS',counts,'zeros',zeros,'retained IRAO',retained,'nonaligned',nonaligned)
