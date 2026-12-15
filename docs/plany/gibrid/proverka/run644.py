from run592 import D,P,repo,read,sha,INPUT
from core644 import *
import pandas as pd
import subprocess,hashlib
card='docs/plany/gibrid/kartochki/K647_krug644.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','ee5a1ea4e:'+card],cwd=D)
def write(tag,entries):
 pd.DataFrame(entries).to_csv(D/(tag+'644.csv'),mode='x',index=False)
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
 assert 'Ran 32 tests' in (D/'TEST644_1.txt').read_text() and '\nOK\n' in (D/'TEST644_1.txt').read_text()
 import run642
 run642.precheck()
 old=pd.read_csv(D/'support642.csv').set_index(['branch','block','h','signal'])
 entries=[];failure=[];personal=[]
 for br,y in [('full',2016),('T2019',2018)]:
  raw,dates,obs=panel(y)
  data=axis(raw.loc[raw.date.dt.year<y])
  bnd=np.datetime64(str(y)+'-01-01')
  archive=records(dates,obs,data,bnd)
  mem={h:[] for h in H}
  for period in blocks(y)[1:-1]:
   blk=str(period)
   days=dates[(dates>=period.start_time.to_datetime64())&(dates<=period.end_time.to_datetime64())]
   X,u=query(days,dates,obs,archive)
   for size in (1,len(days)):
    cut=dates<days[size-1]
    snaps=records(dates[cut],obs[cut],data,days[size-1])
    trimmed=query(days[:size],dates[cut],obs[cut],snaps)
    for left,right in zip((X,u),trimmed):np.testing.assert_array_equal(left[:size],right)
   for h in H:
    seq=sample(data,days,h,archive)
    extra=[]
    for j,t in enumerate('FPR'):
     key=dict(branch=br,block=blk,h=h,signal=t)
     current=[]
     for i,(ds,y0) in enumerate(data):
      ids=np.flatnonzero((ds>=days[0])&(ds<=days[-1]))
      seen=X[days.searchsorted(ds[ids[:-h]]),i,14+6*j]>0
      current.append(int(sum(seen&(y0[ids[h:]]>0))))
     extra.append(rows_for(seq,j,X,days))
     ok=old.loc[(br,blk,h,t),'active'] and min(current)>0
     for k,mode in enumerate('RLGEU'):
      n,ctr,spread,ds,ids,x,r,w,v=prepare(mem[h],j,k)
      count=n*(spread>1.e-12)
      assert (v<days[0]).all()
      key['days'+mode]=len(ds);key['min'+mode]=int(min(count))
      for i,name in enumerate(NAMES):
       personal.append(dict(branch=br,block=blk,h=h,signal=t,rule=mode,ticker=name,n=n[i],active=count[i],current=current[i]))
      ok=ok and len(ds)>=22 and min(count)>0
     entries.append(dict(**key,current=min(current),active=bool(ok)))
    mem[h].append(extra)
 tab=pd.DataFrame(entries)
 if save:
  write('support',entries);write('personal',personal);write('bars',BARS);write('input',INPUT)
 assert (D/'support644.csv').read_text()==tab.to_csv(index=False)
 INPUT.clear()
 for key,g in tab.groupby(['branch','h','signal']):
  print('new',key,g.active.sum(),len(g),flush=True)
  try:gate(g.active.tolist())
  except ValueError:failure.append(key)
 print('failures',failure)
 if failure:raise ValueError('unsupported')
def generate(save=False,features=False,pairs=False):
 precheck()
 import run618
 capture=pd.read_csv(D/'freeze618.csv',dtype={'block':str}).set_index(['branch','block','h','rule']).sha256.to_dict()
 old=pd.read_csv(D/'freeze642.csv',dtype={'block':str}).set_index(['branch','block','h','rule']).sha256.to_dict()
 probref=pd.read_csv(D/'post642.csv',dtype={'block':str}).set_index(['branch','block','h','rule']).sha256.to_dict()
 params=[];counts=[];feat=[];opened=[];freeze=[];probs=[];duplicate={};last=None
 for meta,days,block,axes,pack,parent in run618.generate(False):
  br,blk=meta.values();c=days[0]
  if last!=br:
   raw,dates,obs=panel(2016 if br=='full' else 2018)
   allaxes=axis(raw)
   archive=records(dates,obs,allaxes,dates[-1]+1)
   mem={h:[] for h in H};extra={h:[] for h in H};last=br
  oldhist=prefix(archive,c)
  base,stamp=query(days,dates,obs,archive)
  if save:
   print('block',br,blk,flush=True)
   cuts=[]
   for n in (1,len(days)):
    sel=dates<days[n-1]
    data=records(dates[sel],obs[sel],allaxes,days[n-1])
    a,st=query(days[:n],dates[sel],obs[sel],data)
    np.testing.assert_array_equal(a,base[:n]);np.testing.assert_array_equal(st,stamp[:n])
    cuts.append((n,a))
   for j,s in enumerate(days):
    for i,name in enumerate(NAMES):
     opened.append(dict(**meta,s=str(s),ticker=name,u=str(stamp[j,i]),**{'x'+str(l):int(val) for l,val in enumerate(base[j,i,:14])}))
  F={};allb={};fits={}
  for h in H:
   key=dict(**meta,h=h);path=parent[h][:,:,[0,1,2,3,5]]
   for j,r in enumerate(RULES[:5]):assert sha(path[:,:,j])==capture[br,blk,h,r]
   beta=fits[h]=train(oldhist,mem[h],h,c)
   fit=regress(extra[h],beta,c)
   F[h],post,allb[h],cl=forecasts(path,base,beta,fit)
   x=base
   feat.append(dict(**key,days=len(days),sha256=sha(x)))
   if features:yield x
   if save:
    for n,a in cuts:
     f,pp,_,_=forecasts(path[:n],a,beta,fit)
     np.testing.assert_array_equal(f,F[h][:n])
     for name,p in pp.items():np.testing.assert_array_equal(p,post[name][:n])
   seq=pool(mem[h])
   for j,r in enumerate(RULES):
    f=F[h][:,:,j];digest=sha(f)
    assert duplicate.setdefault((blk,h,r),digest)==digest
    freeze.append(dict(**key,rule=r,days=len(days),sha256=digest))
    if j<5:continue
    pc=r[0]+'R'
    if r[1]=='C':
     assert digest==old[br,blk,h,pc]
     assert sha(post[pc])==probref[br,blk,h,pc]
     probs.append(dict(**key,rule=pc,days=len(days),sha256=sha(post[pc])))
    if save:
     ref=F[h][:,:,RULES.index(r[0]+'C')]
     changed=(abs(f-ref)>1.e-14+1.e-10*abs(ref)).sum(0)
     toXP=(abs(f-path[:,:,1])>1.e-14+1.e-10*abs(path[:,:,1])).sum(0)
     for i,name in enumerate(NAMES):
      counts.append(dict(**key,rule=r,ticker=name,different=changed[i],xp=toXP[i]))
      expiry=max((str(a[1].max()) if len(a[1]) else '') for a in seq)
      q=fit.get(r)
      ch='FPR'.index(r[0]);act=base[:,i,2+ch]>0;seen=base[:,i,14+6*ch]>0
      assert not (seen&~act).any()
      other={} if q is None else dict(n=q['n'][i],center=q['mean'][i],varying=int(q['spread'][i]>1.e-12),days=q['days'],scale=q['scale'],theta=q['global_slope'],kkt=q['err'])
      params.append(dict(**key,rule=r,ticker=name,last=expiry,capped=cl[r][i],observed=seen.sum(),missing=(act&~seen).sum(),changed=(f[:,i]!=ref[:,i]).sum(),**other))
   if save:
    pd.DataFrame(freeze[-23:]).to_csv(D/'freeze644.csv',mode='x' if len(freeze)==23 else 'a',header=len(freeze)==23,index=False)
   if 'Q' in blk:
    sampleq=sample(allaxes,days,h,archive,path[:,:,1])
    mem[h].append(sampleq)
    extra[h].append([rows_for(sampleq,j,base,days,F[h],path) for j in range(3)])
  if not features and not pairs:yield meta,days,block,axes,(pack,archive,allb,fits),F
 assert len(freeze)==1242 and len(feat)==54 and len(probs)==162
 if save:
  for tag,val in [('opened',opened),('features',feat),('counts',counts),('params',params),('source',INPUT),('post',probs)]:
   pd.DataFrame(val).fillna(0.).to_csv(D/(tag+'644.csv'),mode='x',index=False);print(tag,len(val))
  print('PASS 1242 SHA, 270 reused outputs and 36 physical cuts')
if __name__=='__main__':list(generate(True))
