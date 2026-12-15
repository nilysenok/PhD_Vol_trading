"""Audit support, ranks and maturity with raw S01 date sets, not fitting routines."""
from score597 import *
dates=load(D/'dates597.csv.gz')
x=load(D/'inputs597.csv.gz')
beta=load(D/'params597.csv')
assert dates[['branch','block','day','ticker']].equals(x[['branch','block','day','ticker']])
assert (x.x0==dates.valid).all()
def rank(X):
 norms=np.linalg.svd(X,compute_uv=False)
 return (norms>1e-10*norms[0]).sum()
recomputed=0;bad=0;dups=0;nvalid=0
for branch,year in [('full',2016),('T2019',2018)]:
 raw=read(year);axis_by_name={}
 quote=market(year)
 day=quote.begin.dt.normalize()
 slot=quote.begin-day
 valid=slot.isin(pd.timedelta_range('10:00:00',periods=51,freq='10min'))&(quote.end<quote.begin+pd.Timedelta(minutes=10))
 count=day[valid].value_counts()
 days=set(count[count==51].index.strftime('%Y-%m-%d'))
 assert len(days)==(528 if year==2016 else 962)
 for name in NAMES:
  z=raw[raw.ticker==name]
  valid=(z.rv>0)&~((z.date=='2015-01-20')&(name=='IRAO'))
  start=z.date[valid].iloc[21]
  axis_by_name[name]=set(z.date[(z.date>start)&~((name=='IRAO')&(z.date=='2015-01-20'))].dt.strftime('%Y-%m-%d'))
 for i,ticker in enumerate(NAMES):
  z=raw[raw.ticker==ticker];d=z.date.values.astype('datetime64[D]')
  sel=dates[(dates.branch==branch)&(dates.ticker==ticker)]
  pos=d.searchsorted(np.array(sel.day.values,dtype='datetime64[D]'))
  np.testing.assert_array_equal(d[pos-2].astype(str),sel.e)
  np.testing.assert_array_equal(d[pos-1].astype(str),sel.u)
  for ix,e,u in zip(sel.index,sel.e,sel.u):
   keep=sum(1<<j for j,nm in enumerate(NAMES) if nm!=ticker and e in axis_by_name[nm] and u in axis_by_name[nm])
   if not(e in axis_by_name[ticker] and u in axis_by_name[ticker]):keep=0
   assert int(x.at[ix,'mask'])==keep
   assert bool(x.at[ix,'x0'])==(bin(keep).count('1')>=12 and e in days and u in days)
   bad+=not bool(x.at[ix,'x0'])
   recomputed+=1
  for h in H:
   labs=pd.DataFrame({'day':d[:-h].astype(str),'tp':d[h:].astype(str)})
   rows=x.loc[sel.index].merge(labs,on='day',validate='one_to_one')
   ok=(rows.x0==1)&(pd.to_datetime(rows.day).dt.to_period('Q')==pd.to_datetime(rows.tp).dt.to_period('Q'))
   if ticker=='IRAO':ok&=(rows.day!='2015-01-20')&(rows.tp!='2015-01-20')
   for block in blocks(year)[1:]:
    begin=str(block.start_time.date());elig=rows[ok&(rows.tp<begin)]
    if not len(elig):raise AssertionError
    fit=beta[(beta.branch==branch)&(beta.block==str(block))&(beta.h==h)&(beta.ticker==ticker)]
    assert len(fit)==11 and (fit.n==len(elig)).all() and (fit['last']==elig.tp.max()).all()
    xx=elig[['x'+str(k) for k in range(16)]].values
    for ds in DES:
     actual=rank(design(xx,ds))
     models=fit[fit.rule==ds]
     assert (models['rank']==actual).all()
     dups+=len(models)*(actual<9+len(DES[ds]))
     nvalid+=len(models)
print('direct masks',recomputed,'fallback',bad,'rank and maturity checks',nvalid,'non-full-rank',dups)
print('PASS')
