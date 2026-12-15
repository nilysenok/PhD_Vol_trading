from core765 import *
from run711 import D,P,repo,read,INPUT,subprocess,load,seal,hashlib,pd
from bars660 import digest,audit
import gzip
card='docs/plany/gibrid/kartochki/K768_krug765.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','4c8b86f68:'+card],cwd=D)
def put(f,buf):
 if f.exists():assert f.read_bytes()==buf
 else:
  with f.open('xb') as h:h.write(buf)
def output(tag,rec):
 f=D/f'{tag}765.csv'
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 if tag=='gate':print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 put(f,buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def inputs(year):
 cond=filters(year)
 from pre728 import source
 _,anchors,a=source(year,'full' if year==2016 else 'T2019')
 assert len(anchors)==4*(year-2015)+1
 end=f'{year}-12-31'
 ref=pd.read_csv(P/'g006/parts/a558/sources.csv')
 ref=ref[ref.end==end].set_index('ticker')
 assert set(ref.rv_sha)=={digest(a)}
 bars=[]
 for nm in NAMES:
  src=repo.parent/'PhD_Vol_trading_gl3v_xgb/moex_discovery/data/dataset_final/01_stocks/candles_10m'/(nm+'.parquet')
  bar=pd.read_parquet(src,columns=['timestamp','open','close'],filters=cond).sort_values('timestamp').reset_index(drop=True)
  assert len(bar)==ref.loc[nm,'rows'] and digest(bar)==ref.loc[nm,'sha256']
  assert bar.timestamp.dt.year.between(2014,year).all() and bar.timestamp.is_unique
  bars.append(bar)
 records=[]
 for nm,bar in zip(NAMES,bars):
  derived=audit(bar)
  assert digest(derived)==ref.loc[nm,'derived_sha']
  z=a[a.ticker==nm]
  np.testing.assert_equal(derived.date.to_numpy(),z.date.to_numpy())
  np.testing.assert_equal(derived.rv.to_numpy(),z.rv.to_numpy())
  records.append((z.date.to_numpy(dtype='datetime64[D]'),bar.timestamp.to_numpy(),bar.close.to_numpy(float),z.rv.to_numpy(float),nm))
 print('PASS inputs',year,len(a),sum(map(len,bars)),flush=True)
 return a,records
def check_trim(records,hs,t):
 cal=[]
 for d,s,x,y,nm in records:
  keep=d<t
  d=d[keep];y=y[keep]
  j=s.searchsorted(t)
  begin=s.searchsorted(d[-1])
  Y,row=prices(d[-1:],s[begin-1:j],x[begin-1:j])[0]
  norm=list(normal(d[-23:],y[-23:],nm))[-1]
  cal.append({d[-1]:(Y,row,norm)})
 v=query(hs,np.array([t]))[0]
 for d in set(next(iter(a)) for a in cal):
  # Recompute the d panel even when a donor also has a later record before t.
  prior=[]
  for dates,s,x,y,nm in records:
   r=dates.searchsorted(d)
   if r==len(dates) or dates[r]!=d:prior.append({});continue
   j=s.searchsorted(d);k=s.searchsorted(d+np.timedelta64(1,'D'))
   assert s[k-1]<t
   Y,row=prices(dates[r:r+1],s[j-1:k],x[j-1:k])[0]
   norm=list(normal(dates[r-22:r+1],y[r-22:r+1],nm))[-1]
   prior.append({d:(Y,row,norm)})
  cur=one(prior,d)
  for i,q in enumerate(cal):
   if d in q:
    assert q==prior[i]
    np.testing.assert_equal(v[i],cur[i])
def run():
 seal('SYNTH765.txt')
 assert (D/'TEST765_0.txt').read_text().endswith('OK\n')
 old=load(D/'support746.csv').set_index(['branch','block','h'])
 INPUT.clear()
 files=[];annual=[];supp=[];gate=[];past=None
 for br,year in [('full',2016),('T2019',2018)]:
  a,rec=inputs(year)
  cal=[collect(*t) for t in rec];days=np.unique(a.date.to_numpy(dtype='datetime64[D]'))
  hs=history(cal,days)
  if past is not None:
   for (d,v),(dd,w) in zip(past,hs):
    np.testing.assert_equal(d,dd[:len(d)]);np.testing.assert_equal(v,w[:len(d)])
  past=hs
  data=np.concatenate([v for d,v in hs]).astype('<i8')
  assert len(data)==len(a)
  buf=data.tobytes()
  files.append(dict(branch=br,rows=len(data),sha256=hashlib.sha256(buf).hexdigest()))
  put(D/f'daily765_{year}.gz',gzip.compress(buf,mtime=0))
  for nm,(ds,z) in zip(NAMES,hs):
   years=ds.astype('datetime64[Y]').astype(int)+1970
   for y in range(2014,year+1):
    w=z[years==y]
    C=w[:,5].tolist();Z=w[:,7];D2=w[:,6].tolist()
    sums=[sum(col.tolist()) for col in w.T]
    assert max(map(abs,sums))<2**63
    names='double single c d z w wc wd wz cov concentration'.split()
    order=['n','f','m',*names,*['a_'+nm0 for nm0 in names],*'s s12 sc sc12 se se12 peer'.split()]
    assert len(order)==len(sums)==32
    annual.append(dict(branch=br,ticker=nm,year=y,days=len(w),local=(w[:,0]>0).sum(),complete=(w[:,0]==24).sum(),common=(w[:,2]>=9).sum(),weighted=w[:,1].sum(),nl=(Z!=0).sum(),ns=(w[:,25]!=0).sum(),nw=(w[:,12]!=0).sum(),positive=(Z>0).sum(),above=sum(d>c for c,d in zip(C,D2)),below=sum(d*U<c*c for c,d in zip(C,D2)),**dict(zip(order,sums))))
  base={h:(set(),set(),[]) for h in H}
  seen={}
  for p in [*pd.period_range('2015Q1',f'{year-1}Q4',freq='Q'),pd.Period(year,freq='Y')]:
   block=str(p);cut=np.datetime64(p.start_time,'D')
   s=days[(days>=cut)&(days<=np.datetime64(p.end_time,'D'))]
   for t in (s[0],s[-1]):check_trim(rec,hs,t)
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
