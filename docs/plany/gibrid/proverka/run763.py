from run762 import D,P,repo,read,INPUT,subprocess,load,seal,pd,put,inputs,check_trim,gzip
from core763 import *
card='docs/plany/gibrid/kartochki/K766_krug763.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','abd2a0e3a:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}763.csv'
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 if tag=='gate':print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 put(f,buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
def trim(cal,t,arr):
 cut=[]
 for book in cal:
  keys=[d for d in book if d<t][-30:]
  cut.append({k:book[k] for k in keys})
 d=np.unique(np.concatenate([list(book) for book in cut]))
 np.testing.assert_equal(ask(measure(cut,d),[t])[0],arr)
def run():
 seal('SYNTH763.txt');seal('FREEZE762.txt')
 assert (D/'TEST763_0.txt').read_text().endswith('OK\n')
 for tag,sha in [('files','1d26d783cec9590eea7a2adee80f2ae12534a07424095db84edbf26d5112f489'),('support','3cc358a6a6a736997a617ce7022f63ffb5342561cae7f986f80739707fe861fe')]:
  assert hashlib.sha256((P/f'early_762/{tag}.csv').read_bytes()).hexdigest()==sha
 old=load(D/'support762.csv').set_index(['branch','block','h','signal'])
 signed=load(D/'files762.csv').set_index('branch')
 INPUT.clear()
 files=[];annual=[];supp=[];geo=[];gate=[];past=None;passmap={}
 for br,year in [('full',2016),('T2019',2018)]:
  a,rec=inputs(year)
  cal=[collect(*t) for t in rec];days=np.unique(a.date.to_numpy(dtype='datetime64[D]'))
  hs=history(cal,days)
  assert digest(np.concatenate([v for d,v in hs]))==signed.at[br,'sha256']
  ext=measure(cal,days)
  if past is not None:
   for (d,v),(dd,w) in zip(past,ext):
    np.testing.assert_equal(d,dd[:len(d)]);np.testing.assert_equal(v,w[:len(d)])
  past=ext
  data=np.concatenate([v for d,v in ext]).astype('<i8')
  assert len(data)==len(a)
  files.append(dict(branch=br,rows=len(data),sha256=digest(data)))
  put(D/f'daily763_{year}.gz',gzip.compress(data.tobytes(),mtime=0))
  for nm,(ds,z),(_,raw) in zip(NAMES,ext,hs):
   years=ds.astype('datetime64[Y]').astype(int)+1970
   for y in range(2014,year+1):
    w=z[years==y];q=raw[years==y]
    annual.append(dict(branch=br,ticker=nm,year=y,days=len(w),local=q[:,2:5].sum(),common=q[:,7].sum(),**dict(zip(extra,w.sum(0)))))
  seen={}
  for p in [*pd.period_range('2015Q1',f'{year-1}Q4',freq='Q'),pd.Period(year,freq='Y')]:
   block=str(p);cut=np.datetime64(p.start_time,'D')
   s=days[(days>=cut)&(days<=np.datetime64(p.end_time,'D'))]
   daily=query(hs,s);new=ask(ext,s)
   for idx in [0,-1]:
    check_trim(rec,hs,s[idx])
    trim(cal,s[idx],new[idx])
   oldsha=digest(daily);sha=digest(new)
   print(br,block,sha,flush=True)
   ok={k:True for k in 'xvr'}
   for sig,strong,n,(r,wo,v,u) in geometry(daily,new):
    geo.append(dict(branch=br,block=block,signal=sig,strong=strong,n=n,rank=r,without=wo,raw=v,rms=u))
    ok[sig[-1]] &= r==wo+1 and u>1.e-6
   for h in H:
    z=old.loc[(br,block,h,'x')]
    assert all(old.at[(br,block,h,k),'sha256']==oldsha for k in 'xvc')
    y,v,m=label(a,s,h)
    assert (v[m]<=s[-1]).all() and (s[np.where(m)[0]]<v[m]).all()
    for k in signals:
     train_days,train_count=seen.setdefault((h,k),(set(),np.zeros(17,int)))
     non=(daily[:,:,fields.index(k)] if k in fields else new[:,:,extra.index(k)])!=0
     w=non&(y>0);cnt=w.sum(0)
     active=int(z.days>=22 and z.names==17 and z.personal>0 and len(train_days)>=22 and (train_count>0).sum()>=9 and (cnt>0).sum()>=9)
     strict=int(active and min(cnt.min(),train_count.min())>=1)
     supp.append(dict(branch=br,block=block,h=h,signal=k,days=z.days,n=z.n,names=z.names,last=z['last'] if z.n else '',old_days=len(train_days),old_names=(train_count>0).sum(),old_min=train_count.min(),personal=(y>0).sum(0).min(),new_days=w.any(1).sum(),new_names=(cnt>0).sum(),new_min=cnt.min(),active=active,strict=strict,sha256=sha))
     if k in 'xvr':passmap.setdefault((br,h,k),[]).append(int(strict and ok[k]))
     else:passmap[(br,h,k[-1])][-1]&=strict
     if 'Q' in block:
      train_count+=(m&non).sum(0)
      train_days.update(s[(non&m).any(1)])
 src=D/'source636.csv'
 assert hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name in (D/'SHA636.txt').read_text()
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(src),check_exact=True)
 for (br,h,k),a in passmap.items():
  gate.append(dict(branch=br,h=h,signal=k,wins=sum(a[:-1]),outer=a[-1],passed=int(a[-1] and 4*sum(a[:-1])>=3*(len(a)-1))))
 for tag,x in [('files',files),('annual',annual),('support',supp),('geometry',geo),('gate',gate)]:output(tag,x)
 print('PASS')
if __name__=='__main__':run()
