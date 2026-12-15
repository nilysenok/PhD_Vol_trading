from run592 import D,P,repo,read,sha,INPUT
from core647 import *
import pandas as pd
import subprocess,hashlib
card='docs/plany/gibrid/kartochki/K650_krug647.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','fddf13b67:'+card],cwd=D)
def write(tag,entries):
 pd.DataFrame(entries).to_csv(D/(tag+'647.csv'),mode='x',index=False)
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
 assert 'Ran 38 tests' in (D/'TEST647_0.txt').read_text() and '\nOK\n' in (D/'TEST647_0.txt').read_text()
 import run618
 run618.precheck()
 old=pd.read_csv(D/'support618.csv').set_index(['branch','block','h'])
 entries=[];failure=[];personal=[];prior={}
 for br,y in [('full',2016),('T2019',2018)]:
  raw,dates,obs=panel(y)
  data=axis(raw.loc[raw.date.dt.year<y])
  mem={h:[] for h in H}
  for period in blocks(y)[1:-1]:
   blk=str(period)
   days=dates[(dates>=period.start_time.to_datetime64())&(dates<=period.end_time.to_datetime64())]
   X,u,W,N=check(days,dates,obs)
   assert prior.setdefault(blk,sha(X))==sha(X)
   for h in H:
    extra=[]
    for j,t in enumerate('DQF'):
     key=dict(branch=br,block=blk,h=h,signal=t)
     current=[len(a[0]) for a in pairs_for(data,days,X,j,h,positive=True)]
     extra.append(pairs_for(data,days,X,j,h))
     ok=old.loc[(br,blk,h),'second'] and min(current)>0
     dataq=prepare2(mem[h],j)
     n,_,_,_,v,_,_,x=dataq
     assert (v<days[0]).all()
     for mode in 'RLEGUC':
      allowed,ds,_=mask(dataq,mode)
      count=n*allowed
      key['days'+mode]=len(ds);key['min'+mode]=int(min(count))
      for i,name in enumerate(NAMES):
       personal.append(dict(branch=br,block=blk,h=h,signal=t,rule=mode,ticker=name,n=n[i],active=count[i],current=current[i]))
      ok=ok and len(ds)>=22 and min(count)>0
     for code,l,r in [('L',2,3),('U',2,4),('C',0,1)]:
      rho=distance(x,l,r)
      key['cosine'+code]=rho
      ok=ok and rho<1.-1.e-12
     entries.append(dict(**key,current=min(current),active=bool(ok)))
    mem[h].append(extra)
 tab=pd.DataFrame(entries)
 if save:
  write('support',entries);write('personal',personal);write('bars',BARS);write('input',INPUT)
 assert (D/'support647.csv').read_text()==tab.to_csv(index=False)
 INPUT.clear()
 for key,g in tab.groupby(['branch','h','signal']):
  print('new',key,g.active.sum(),len(g),flush=True)
  try:gate(g.active.tolist())
  except ValueError:failure.append(key)
 print('failures',failure)
 if failure:raise ValueError('unsupported')
def generate(save=False,features=False,pairs=False):
 assert 'failures []' in (D/'SUPPORT647_0.txt').read_text()
 assert all("OK" in line for line in subprocess.check_output(['shasum','-a','256','-c','PREFREEZE647.txt'],cwd=D).decode().splitlines())
 import run618
 capture=pd.read_csv(D/'freeze618.csv',dtype={'block':str}).set_index(['branch','block','h','rule']).sha256.to_dict()
 sr=pd.read_csv(D/'freeze646.csv',dtype={'block':str}).set_index(['branch','block','h','rule']).sha256.to_dict()
 params=[];counts=[];feat=[];opened=[];freeze=[];graphs=[];duplicate={};last=None
 for meta,days,block,axes,pack,parent in run618.generate(False):
  br,blk=meta.values();c=days[0]
  if last!=br:
   raw,dates,obs=panel(2016 if br=='full' else 2018)
   allaxes=axis(raw)
   mem={h:[] for h in H};last=br
  X,stamp,W,N=(check if save else query)(days,dates,obs)
  assert duplicate.setdefault(blk,sha(X))==sha(X)
  if save:
   print('block',br,blk,flush=True)
   for i,j in zip(*np.where(~np.eye(17,dtype=bool))):
    graphs.append(dict(**meta,left=i,right=j,n=int(N[i,j]),S=W[0,i,j],V=W[1,i,j],A=W[2,i,j],D=W[3,i,j]))
   for j,s in enumerate(days):
    for i,name in enumerate(NAMES):
     opened.append(dict(**meta,s=str(s),ticker=name,d=str(stamp[j])))
  F={}
  for h in H:
   key=dict(**meta,h=h);path=parent[h][:,:,[0,1,2,3,5]]
   for j,r in enumerate(RULES[:5]):assert sha(path[:,:,j])==capture[br,blk,h,r]
   fit=regress(mem[h],c)
   F[h],cl=forecasts(path,X,fit)
   feat.append(dict(**key,days=len(days),sha256=sha(X)))
   if features:yield X
   if save:
    for n in (1,len(days)):
     f,_=forecasts(path[:n],X[:n],fit)
     np.testing.assert_array_equal(f,F[h][:n])
   for j,r in enumerate(RULES):
    f=F[h][:,:,j];digest=sha(f)
    assert duplicate.setdefault((blk,h,r),digest)==digest
    freeze.append(dict(**key,rule=r,days=len(days),sha256=digest))
    if r in ['DG','QG','FG']:assert digest==sr[br,blk,h,'SR']
    if j<5 or not save:continue
    ix='DQF'.index(r[0]);act=ready(X,ix)
    expiry=max((str(a[1].max()) if len(a[1]) else '') for b in mem[h] for a in b[ix]) if mem[h] else ''
    expiry_all=max((str(a[1].max()) if len(a[1]) else '') for b in mem[h] for sets in b for a in sets) if mem[h] else ''
    diff=abs(f-path[:,:,1])>1.e-14+1.e-10*abs(path[:,:,1])
    q=fit[r]
    for i,name in enumerate(NAMES):
     counts.append(dict(**key,rule=r,ticker=name,different=diff[:,i].sum()))
     params.append(dict(**key,rule=r,ticker=name,last=expiry,ready=act[:,i].sum(),changed=(f[:,i]!=path[:,i,1]).sum(),n=q['n'][i],varying=int(q['active'][i]),days=q['days'],**{nm+str(k):a[k] for k in [0,1] for nm,a in [('center',q['center'][i]),('scale',q['scale']),('theta',q['theta']),('kkt',q['kkt']),('capped',cl[r][i])]}))
   if save:
    pd.DataFrame(freeze[-23:]).to_csv(D/'freeze647.csv',mode='x' if len(freeze)==23 else 'a',header=len(freeze)==23,index=False)
   if 'Q' in blk:mem[h].append([pairs_for(allaxes,days,X,j,h,path[:,:,1]) for j in range(3)])
  if not features:yield meta,days,block,axes,(pack,),F
 assert len(freeze)==1242 and len(feat)==54
 if save:
  for tag,val in [('opened',opened),('features',feat),('counts',counts),('params',params),('source',INPUT),('graph',graphs)]:
   write(tag,val);print(tag,len(val))
  print('PASS 1242 SHA, 270 reused outputs and 36 physical cuts')
if __name__=='__main__':list(generate(True))
