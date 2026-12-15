from run592 import D,P,repo,read,sha,INPUT
from core642 import *
import pandas as pd
import subprocess,hashlib
card='docs/plany/gibrid/kartochki/K645_krug642.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','040cf1a09:'+card],cwd=D)
def write(tag,entries):
 pd.DataFrame(entries).to_csv(D/(tag+'642.csv'),mode='x',index=False)
def blocks(y):
 return [*pd.period_range('2014Q4',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]
FRAMES={};BARS=[]
def digest(x):
 return hashlib.sha256(pd.util.hash_pandas_object(x,index=False).to_numpy().tobytes()).hexdigest()
def panel(y):
 assert y in (2016,2018)
 if y in FRAMES:return FRAMES[y]
 s=read(y);end=f'{y}-12-31'
 dates=np.unique(s.date.to_numpy(dtype='datetime64[D]'))
 ref=pd.read_csv(P/'g006/parts/a558/sources.csv');ref=ref[ref.end==end].set_index('ticker')
 older=pd.read_csv(P/'deep_530/sources.csv').set_index(['end','ticker'])
 k590=pd.read_csv(D/'early_590_checked/bar_sources.csv').set_index(['end','ticker'])
 inv=pd.read_csv(P/'g006/personal/INPUT_AUDIT.csv').set_index(['source_id','block','ticker'])
 cols=['timestamp','open','high','low','close','volume']
 cond=[('timestamp','>=',pd.Timestamp(2014,1,1)),('timestamp','<',pd.Timestamp(y+1,1,1))]
 mat=[]
 for i,name in enumerate(NAMES):
  path=repo.parent/'PhD_Vol_trading_gl3v_xgb/moex_discovery/data/dataset_final/01_stocks/candles_10m'/(name+'.parquet')
  bar=pd.read_parquet(path,columns=cols,filters=cond).sort_values('timestamp').reset_index(drop=True)
  assert bar.timestamp.dt.year.between(2014,y).all() and bar.timestamp.is_unique
  cap=digest(bar[['timestamp','open','close']])
  item=k590.loc[end,name]
  assert cap==ref.loc[name,'sha256']==item.sha256 and len(bar)==ref.loc[name,'rows']==item.rows
  norm=bar.astype({c:'float64' for c in cols[1:]});norm.timestamp=norm.timestamp.astype('datetime64[ns]')
  norm.insert(0,'ticker',name)
  assert digest(norm)==older.loc[(end,name),'sha256'] and len(bar)==older.loc[(end,name),'rows']
  for block,(lo,hi) in dict(A=(2014,2016),B=(2016,2017),C=(2014,2018),D=(2018,2019)).items():
   if hi>y+1:continue
   piece=norm.loc[norm.timestamp.dt.year.between(lo,hi-1)]
   old=inv.loc[('S02',block,name)]
   assert len(piece)==old.rows and digest(piece)==old.sha256_normalized
  BARS.append(dict(year=y,ticker=name,n=len(bar),narrow=cap,norm=digest(norm)))
  own=s.loc[s.ticker==name,'date'].to_numpy(dtype='datetime64[D]')
  mat.append(grid(dates,own,bar.timestamp.to_numpy(),bar.open.to_numpy(float),bar.close.to_numpy(float)))
 R=np.stack(mat,axis=1)
 if y==2018 and 2016 in FRAMES:
  _,od,oq=FRAMES[2016]
  np.testing.assert_array_equal(dates[:len(od)],od)
  np.testing.assert_array_equal(R[:len(od)],oq)
 FRAMES[y]=(s,dates,R)
 return s,dates,R
def precheck(save=False):
 assert 'Ran 26 tests' in (D/'TEST642_0.txt').read_text() and '\nOK\n' in (D/'TEST642_0.txt').read_text()
 entries=[];failure=[]
 for br,y in [('full',2016),('T2019',2018)]:
  raw,dates,obs=panel(y)
  data=axis(raw.loc[raw.date.dt.year<y])
  bnd=np.datetime64(str(y)+'-01-01')
  signals=records(dates,obs,data,bnd)
  assert all((y0[d0<np.datetime64("2014-10-01")]>0).sum()>=22 for d0,y0 in data)
  for h in H:
   n=k=m=0;ok=[];outer=[];first=[None]*17;mem=[];feedback=[[],[],[]]
   for b in blocks(y)[:-1]:
    days=dates[(dates>=b.start_time.to_datetime64())&(dates<=b.end_time.to_datetime64())]
    d,r,z,count=support(data,days,h)
    if str(b)!='2014Q4':
     current=[];available=[]
     ok.append(min(n,m)>=22 and count>0)
     ready=calendar(data,days)[0]
     for i,(ds,yy) in enumerate(data):
      ids=np.flatnonzero((ds>=days[0])&(ds<=days[-1]))
      current.append(sum(yy[ids[h:]]>0))
      req=ids[ready[days.searchsorted(ds[ids])]]
      req=req[req+h<len(ds)]
      j=req[yy[req+h]>=0]
      if len(j) and first[i] is None:first[i]=ds[j[0]+h]
      tag=j[(yy[j+h]>0)&(ds[j+h]<=days[-1])]
      available.append(sum(ds[tag]>first[i]) if first[i] is not None else 0)
     outer.append(ok[-1] and min(available)>0)
     seq=pool(mem)
     ns=min(len(a[0]) for a in seq)
     s,v,events,_=map(np.concatenate,zip(*seq))
     assert (v<days[0]).all()
     nd=len(np.unique(s))
     for j,rule in enumerate('FPR'):
      evidence=[len(np.unique(v[events[:,j]==l])) for l in range(3)]
      on=bool(outer[-1] and nd>=22 and min(ns,min(current),*evidence[:2])>0)
      feedback[j].append(on)
      entries.append(dict(branch=br,block=str(b),h=h,signal=rule,training=n,ready=count,transitions=m,available=ok[-1],minimum=min(available),eligible=outer[-1],training_days=nd,lowest=ns,personal=min(current),n0=evidence[0],n1=evidence[1],n2=evidence[2],active=on))
     mem.append(sample(data,days,h,signals))
    n+=d;k+=r;m+=z
   print('support',br,h,sum(ok),sum(outer),*[sum(g) for g in feedback],len(ok),flush=True)
   for g in (ok,outer,*feedback):
    try:gate(g)
    except ValueError:failure.append((br,h,sum(g)))
 tab=pd.DataFrame(entries).to_csv(index=False)
 if save:
  write('support',entries);write('bars',BARS);write('input',INPUT)
 assert (D/'support642.csv').read_text()==tab
 INPUT.clear()
 print('insufficient',failure)
 if failure:raise ValueError('unsupported')
def generate(save=False,features=False,pairs=False):
 precheck()
 import run618
 capture=pd.read_csv(D/'freeze618.csv',dtype={'block':str}).set_index(['branch','block','h','rule']).sha256.to_dict()
 keycols=['branch','block','h','signal']
 sup=pd.read_csv(D/'support642.csv').set_index(keycols)
 params=[];counts=[];feat=[];opened=[];freeze=[];probs=[];duplicate={};last=None
 for meta,days,block,axes,pack,parent in run618.generate(False):
  br,blk=meta.values();c=days[0]
  if last!=br:
   raw,dates,obs=panel(2016 if br=='full' else 2018)
   allaxes=axis(raw)
   archive=records(dates,obs,allaxes,dates[-1]+1)
   mem={h:[] for h in H};last=br
  old=prefix(archive,c)
  base,stamp=inputs(days,archive)
  if save:
   print('block',br,blk,flush=True)
   cuts=[]
   for n in (1,len(days)):
    data=records(dates,obs,allaxes,days[n-1])
    a,st=inputs(days[:n],data)
    np.testing.assert_array_equal(a,base[:n]);np.testing.assert_array_equal(st,stamp[:n])
    if n==1:
     for o,rep in zip(old,data):
      for left,right in zip(o,rep):np.testing.assert_array_equal(left,right)
    cuts.append((n,a))
   for j,s in enumerate(days):
    for i,name in enumerate(NAMES):
     opened.append(dict(**meta,s=str(s),ticker=name,u=str(stamp[j,i]),**{'x'+str(l):int(val) for l,val in enumerate(base[j,i])}))
  F={};allp={};fits={}
  for h in H:
   key=dict(**meta,h=h);path=parent[h][:,:,[0,1,2,3,5]]
   for j,r in enumerate(RULES[:5]):assert sha(path[:,:,j])==capture[br,blk,h,r]
   beta=fits[h]=train(old,mem[h],h,c)
   F[h],post= predict(path,base,beta);allp[h]=post
   x=base
   feat.append(dict(**key,days=len(days),sha256=sha(x)))
   if features:yield x
   if save:
    for n,a in cuts:
     f,pp=predict(path[:n],a,beta)
     np.testing.assert_array_equal(f,F[h][:n])
     for name,p in pp.items():np.testing.assert_array_equal(p,post[name][:n])
   seq=pool(mem[h])
   if 'Q' in blk:assert len(np.unique(np.concatenate([q[0] for q in seq])))==sup.loc[(br,blk,h,'F'),'training_days']
   for j,r in enumerate(RULES):
    f=F[h][:,:,j];digest=sha(f)
    assert duplicate.setdefault((blk,h,r),digest)==digest
    freeze.append(dict(**key,rule=r,days=len(days),sha256=digest))
    if j<5:continue
    pc=post[r]
    if pairs:yield pc
    assert duplicate.setdefault((blk,h,r,'p'),sha(pc))==sha(pc)
    probs.append(dict(**key,rule=r,days=len(days),sha256=sha(pc)))
    if save:
     ref=path[:,:,1]
     dif=(abs(f-ref)>1.e-14+1.e-10*abs(ref)).sum(0)
     _,pi,_,cnt,mu,ok=beta[r]
     for i,name in enumerate(NAMES):
      counts.append(dict(**key,rule=r,ticker=name,different=dif[i]))
      expiry=seq[i][1]
      other={k+str(z):val[z] for k,val in [('n',cnt[i]),('mu',mu[i]),('pi',pi[i])] for z in range(3)}
      params.append(dict(**key,rule=r,ticker=name,last=str(expiry.max()) if len(expiry) else '',active=int(ok[i]),low=pc[:,i,1].min(),high=pc[:,i,1].max(),**other))
   if save:
    for name,val,num in [('freeze',freeze,23),('post',probs,18)]:
     pd.DataFrame(val[-num:]).to_csv(D/(name+'642.csv'),mode='x' if len(val)==num else 'a',header=len(val)==num,index=False)
   if 'Q' in blk:mem[h].append(sample(allaxes,days,h,archive,path[:,:,1]))
  if not features and not pairs:yield meta,days,block,axes,(pack,archive,allp,fits),F
 assert len(freeze)==1242 and len(feat)==54 and len(probs)==972
 if save:
  for tag,val in [('opened',opened),('features',feat),('counts',counts),('params',params),('source',INPUT)]:write(tag,val);print(tag,len(val))
  print('PASS 1242 SHA, 270 reused outputs and 36 physical cuts')
if __name__=='__main__':list(generate(True))
