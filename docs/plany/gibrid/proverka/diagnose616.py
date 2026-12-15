from score616 import *
x=load(D/'weights616.csv')
y=load(D/'history616.csv')
k=['branch','h','block']
z=load(D/'support616.csv').set_index(k)
assert not y.duplicated(['branch','h','s']).any()
for r in x.itertuples():
 stop=pd.Period(r.block).start_time.strftime('%Y-%m-%d')
 a=y[(y.branch==r.branch)&(y.h==r.h)&(y.s<stop)]
 assert (a.v<stop).all() and (a.s<a.v).all() and len(a)==r.dates
 if r.dates: assert a.v.max()==r.last
 if 'Q' in r.block:
  row=z.loc[(r.branch,r.h,r.block)]
  assert row.history==len(a) and row.ready==len(y[(y.branch==r.branch)&(y.h==r.h)&(y.block==r.block)])
 array=a[['M','I','T']].to_numpy(float)
 A=np.sqrt(1+(np.abs(array).max(1)**2).sum())
 q=array.sum(0)
 np.testing.assert_allclose([r.A,r.q1,r.q2,r.q3],[A,*q],atol=1.e-13,rtol=1.e-13)
 qm,qi,qt=q/A
 odds=np.exp([0,qm,qi,qt])
 np.testing.assert_allclose(odds/odds.sum(),[r.p0,r.p1,r.p2,r.p3],rtol=1.e-13,atol=1.e-13)
 for b,other in [('m','i'),('i','m')]:
  first,second,am,ai=(qm,qi,odds[1],odds[2]) if b=='m' else (qi,qm,odds[2],odds[1])
  after=qt-second
  for label,value in [('F',np.exp(first)),('E',np.exp(after)),('U',odds[3]),('P',1.),('SR',np.sqrt(am*odds[3]/ai)),('WR',min(am,odds[3]/ai)),('JR',(am+odds[3])/(1+ai))]:
   expected=value/(1+value) if len(a)>=22 else 0
   np.testing.assert_allclose(getattr(r,label+b),expected,rtol=1.e-13,atol=1.e-13)
   if label.endswith('R'):assert getattr(r,label+b)==getattr(r,label[0]+'C'+other)
  np.testing.assert_allclose(.5*(r.d0+r.e0+r.d1+r.e1),qt,atol=1.e-13,rtol=1.e-13)
print('Independent supports, temporal boundaries, ARCHIVE, normalization, probabilities, odds and controls PASS',len(x),len(y))
print('maximum pointwise interaction residual',y.error.max(),'max weight diff S vs J',x['diff'].max())
a=np.cosh(.1)-1
b=np.cosh(.2)-np.cosh(.1)
print('half to full saving',a,'penalty',b,'threshold',b/(a+b))
assert round(a,4)==.005 and round(b,4)==.0151 and round(b/(a+b),2)==.75
print(x[x.block.isin(['2016','2018'])].to_string(index=False))
