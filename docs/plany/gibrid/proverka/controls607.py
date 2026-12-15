"""K610 shifts checked directly on date-indexed own records."""
from score607 import *
x=load(D/'inputs607.csv.gz')
past=load(D/'dates607.csv.gz')
p=load(D/'params607.csv')
count=load(D/'counts607.csv')
base=load(D/'freeze607.csv').query("rule=='B'")
c=count.merge(base.drop(columns='rule'),on=['branch','block','h'],validate='many_to_one')
assert (c.active+c.missing+c.no_table==c.days).all() and (c.changed<=c.active).all()
assert c.shape[0]==22032
examined=0;bad=0;checked=0;lags=0
for yr,branch in [(2016,'full'),(2018,'T2019')]:
 raw=read(yr);raw.loc[(raw.ticker=='IRAO')&(raw.date=='2015-01-20'),'rv']=np.nan
 raw['day']=raw.date.dt.strftime('%Y-%m-%d')
 raw['block']=raw.date.dt.to_period('Q').astype(str)
 available={}
 for name in NAMES:
  z=raw[raw.ticker==name]
  available[name]=set(z.day[z.rv.gt(0).rolling(22).sum()==22])
 for i,name in enumerate(NAMES):
  z=raw[raw.ticker==name]
  xx=x[(x.branch==branch)&(x.ticker==name)]
  days=z.day.values.astype(str);loc=np.searchsorted(days,xx.day.values.astype(str))
  np.testing.assert_array_equal(xx.u,days[loc-1]);np.testing.assert_array_equal(xx.e,days[loc-2])
  for row in xx.itertuples():
   usable=[k for k,nm in enumerate(NAMES) if row.u in available[nm] and row.e in available[nm]]
   mask=sum(1<<k for k in usable if k!=i) if i in usable else 0
   assert mask==row.mask and (row.M>=0)==(bin(mask).count('1')>=12)
   examined+=1;bad+=int(row.M<0)
  for h in H:
   a=z[(z.date.dt.year<yr)&(z.block>='2014Q4')].copy()
   a['s']=a.groupby('block').day.shift(h)
   a=a[a.rv.notna()].merge(xx[xx.M>=0][['day']],left_on='s',right_on='day',suffixes=('','_r'),validate='many_to_one')
   b=past[(past.branch==branch)&(past.ticker==name)&(past.h==h)]
   assert len(a)==len(b)==len(a.merge(b,left_on=['day','s'],right_on=['v','s'],validate='one_to_one'))
   lags+=len(a)
   offset=h-(h+1)//2+1
   side=z[['day','block','rv']].copy()
   side['w']=side.groupby('block').day.shift(offset)
   side['wRV']=side.groupby('block').rv.shift(offset)
   actual=b.merge(side,left_on='v',right_on='day',validate='one_to_one')
   assert len(actual)==len(b) and (actual.w_x==actual.w_y).all()
   np.testing.assert_array_equal(actual.wRV,actual.y)
   np.testing.assert_array_equal(np.where(actual.y.isna(),-1,actual.y>actual.f),actual.H)
   np.testing.assert_array_equal(actual.z>1,actual.D)
   keep=actual[actual.wRV.notna()&(actual.peers>=12)]
   for per in blocks(yr)[1:]:
    eligible=keep[keep.v<str(per.start_time.date())]
    model=p[(p.branch==branch)&(p.block==str(per))&(p.h==h)&(p.ticker==name)]
    assert len(model)==30 and (model.n==len(eligible)).all() and (model['last']==eligible.v.max()).all() and (model.lasts==eligible.s.max()).all()
    checked+=len(model)
print('PASS states',examined,'unavailable',bad,'eligible',lags,'params',checked)
print(c.groupby('rule')[['changed','active','missing','no_table']].sum())
