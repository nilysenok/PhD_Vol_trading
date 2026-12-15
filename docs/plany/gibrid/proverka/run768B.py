from run765 import D,P,repo,INPUT,subprocess,load,seal,hashlib,put,inputs
from core768B import *
card='docs/plany/gibrid/kartochki/K771_krug768.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','a827e0c78:'+card],cwd=D)
def markets(year):
 cond=limits(year);end=f'{year}-12-31'
 ref=load(P/'g006/sources/s16/sources.csv')
 allgrids=[]
 for k in fx:
  path=repo.parent/'PhD_Vol_trading_gl3v_xgb/moex_discovery/data/dataset_final/02_external/candles_10m'/(k+'.parquet')
  a=pd.read_parquet(path,columns=['begin','end','close'],filters=cond)
  raw=hashlib.sha256(pd.util.hash_pandas_object(a,index=False).to_numpy().tobytes()).hexdigest()
  r=ref[(ref.end==end)&(ref.instrument==k)].iloc[0]
  assert raw==r.sha256_normalized and len(a)==r.raw_rows,(k,raw)
  a=a.assign(begin=pd.to_datetime(a.begin),end=pd.to_datetime(a.end))
  assert all(a[t].dt.year.between(2014,year).all() for t in ["begin","end"])
  g,buf=grid(a)
  sig=hashlib.sha256(buf).hexdigest()
  assert sig==r.grid_sha256 and len(g)==r.days and g.count().sum()==r.slots,(k,sig)
  print('S16',end,k,len(a),raw,sig,flush=True)
  allgrids.append(g)
 return allgrids
def check_trim(rec,grids,hs,t):
 target={ds[ds.searchsorted(t)-1] for ds,*_ in rec}
 reduced=[g[g.index<t] for g in grids]
 external_days=external([g[g.index.isin(target)] for g in reduced])
 for d in target:
  stocks=[]
  for ds,s,x,y,nm in rec:
   if d not in ds[ds<t]:stocks.append([None]*50);continue
   j=s.searchsorted(d);k=s.searchsorted(d+np.timedelta64(1,'D'))
   assert s[k-1]<t and j>0
   stocks.append(prices(np.array([d]),s[j-1:k],x[j-1:k])[0][1])
  out=market(d,external_days.get(d),stocks)
  for i,(ds,z) in enumerate(hs):
   if ds[ds.searchsorted(t)-1]==d:np.testing.assert_equal(out[i],z[ds.searchsorted(t)-1])
def output(tag,rec):
 f=D/f'{tag}768.csv'
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 if tag=='gate':print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 put(f,buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def run():
 seal('SYNTH768B.txt')
 assert (D/'TEST768_1.txt').read_text().endswith('OK\n')
 old=load(D/'support746.csv').set_index(['branch','block','h'])
 INPUT.clear()
 files=[];annual=[];supp=[];gate=[];past=None
 for br,year in [('full',2016),('T2019',2018)]:
  grids=markets(year)
  a,rec=inputs(year)
  cal=[{d:row for d,(_,row) in zip(ds,prices(ds,s,x))} for ds,s,x,y,nm in rec]
  days=np.unique(a.date.to_numpy(dtype='datetime64[D]'))
  ext=external(grids)
  hs=aligned(cal,ext,days)
  if past is not None:
   for g,z in zip(pastgrids,grids):pd.testing.assert_frame_equal(g,z[z.index.year<=2016],check_exact=True)
   for (d,v),(dd,w) in zip(past,hs):
    np.testing.assert_equal(d,dd[:len(d)]);np.testing.assert_equal(v,w[:len(d)])
  past=hs;pastgrids=grids
  data=np.concatenate([v for d,v in hs]).astype('<i8')
  assert len(data)==len(a)
  files.append(dict(branch=br,rows=len(data),sha256=hashlib.sha256(data.tobytes()).hexdigest()))
  print(files[-1],flush=True)
  for nm,(ds,z) in zip(NAMES,hs):
   years=ds.astype('datetime64[Y]').astype(int)+1970
   for y in range(2014,year+1):
    w=z[years==y]
    sums=[sum(col.tolist()) for col in w.T]
    assert max(map(abs,sums))<2**63
    order=[k+str(j) for k in 'aipfr' for j in range(10)]+['shock','relative','lead']
    a1,i1,p1,f1,r1=w[:,8:50:10].T>0
    annual.append(dict(branch=br,ticker=nm,year=y,days=len(w),joint=(w[:,:8].sum(1)>0).sum(),triple=(w[:,30:38].sum(1)>0).sum(),wa=a1.sum(),wd=(i1&p1).sum(),wt=(f1&r1).sum(),na=(w[:,50]!=0).sum(),nd=(w[:,51]!=0).sum(),nt=(w[:,52]!=0).sum(),**dict(zip(order,sums))))
  base={h:(set(),set(),[]) for h in H}
  seen={}
  for p in [*pd.period_range('2015Q1',f'{year-1}Q4',freq='Q'),pd.Period(year,freq='Y')]:
   block=str(p);cut=np.datetime64(p.start_time,'D')
   s=days[(days>=cut)&(days<=np.datetime64(p.end_time,'D'))]
   for t in (s[0],s[-1]):check_trim(rec,grids,hs,t)
   daily=query(hs,s)
   sha=hashlib.sha256(daily.tobytes()).hexdigest()
   for h in H:
    z=old.loc[(br,block,h)]
    y,v,m=label(a,s,h)
    t,idx,dates=base[h]
    assert (len(t),len(idx),len(dates))==(z.days,z.names,z.n)
    if dates:assert max(dates)<cut and str(max(dates))==z['last']
    assert (m<=((v<=s[-1])&(s[:,None]<v))).all()
    r,i=np.where(m);t.update(s[r]);idx.update(i);dates.extend(v[m])
    for k in signals:
     train_days,train_count=seen.setdefault((h,k),(set(),np.zeros(17,int)))
     non=daily[:,:,signals[k]]!=0
     w=non&(y>0);new=w.sum(0)
     active=int(z.active and len(train_days)>=22 and (train_count>0).sum()>=9 and (new>0).sum()>=9)
     supp.append(dict(branch=br,block=block,h=h,signal=k,days=z.days,n=z.n,names=z.names,last=z['last'] if z.n else '',old_days=len(train_days),old_names=(train_count>0).sum(),old_min=train_count.min(),personal=(y>0).sum(0).min(),new_days=w.any(1).sum(),new_names=(new>0).sum(),new_min=new.min(),active=active,strict=int(active and min(new.min(),train_count.min())>=1),sha256=sha))
     if 'Q' in block:
      train_count+=(m&non).sum(0)
      train_days.update(s[(non&m).any(1)])
 src=D/'source636.csv'
 assert hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name in (D/'SHA636.txt').read_text()
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(src),check_exact=True)
 for (br,h,k),t in pd.DataFrame(supp).groupby(['branch','h','signal']):
  info=dict(branch=br,h=h,signal=k)
  for pre,col in [('','active'),('f','strict')]:
   a=t[col].to_numpy()
   info[pre+'wins']=a[:-1].sum()
   info[pre+'outer']=a[-1]
   info[pre+'passed']=int(a[-1] and 4*sum(a[:-1])>=3*(len(a)-1))
  gate.append(info)
 for tag,x in [('files',files),('annual',annual),('support',supp),('gate',gate)]:output(tag,x)
 print('PASS')
if __name__=='__main__':run()
