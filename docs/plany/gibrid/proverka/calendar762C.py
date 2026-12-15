from run762 import *
seal('FREEZE762.txt')
ref=load(D/'support762.csv').fillna({'last':''})
for br,year in [('full',2016),('T2019',2018)]:
 a=read(year);days=np.unique(a.date.to_numpy(dtype='datetime64[D]'))
 seen={h:(set(),set(),[]) for h in H}
 for p in [*pd.period_range('2015Q1',f'{year-1}Q4',freq='Q'),pd.Period(year,freq='Y')]:
  block=str(p);cut=np.datetime64(p.start_time,'D')
  s=days[(days>=cut)&(days<=np.datetime64(p.end_time,'D'))]
  for h,(t,idx,vv) in seen.items():
   y,v,m=label(a,s,h)
   assert not vv or max(vv)<cut
   tab=ref[(ref.branch==br)&(ref.block==block)&(ref.h==h)]
   for r in tab.itertuples():
    assert (r.days,r.n,r.names,r.last,r.personal)==(len(t),len(vv),len(idx),str(max(vv)) if vv else '',(y>0).sum(0).min())
    assert r.active==int(len(t)>=22 and len(idx)==17 and r.personal>=1 and r.old_days>=22 and r.old_names>=9 and r.new_names>=9)
   j,i=np.where(m);t.update(s[j]);idx.update(i);vv.extend(v[m])
 print(br,'calendar PASS')
