from run592 import D,P,repo,read,sha,INPUT
from core638 import *
import pandas as pd
import subprocess,hashlib
card='docs/plany/gibrid/kartochki/K641_krug638.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','2f069dd57:'+card],cwd=D)
def write(tag,entries):
 pd.DataFrame(entries).to_csv(D/(tag+'638.csv'),mode='x',index=False)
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
  mat.append(packed(dates,own,bar.timestamp.to_numpy(),bar.open.to_numpy(float),bar.close.to_numpy(float),bar.volume.to_numpy(float)))
 R=np.stack(mat,axis=1)
 if y==2018 and 2016 in FRAMES:
  _,od,oq=FRAMES[2016]
  np.testing.assert_array_equal(dates[:len(od)],od)
  np.testing.assert_array_equal(R[:len(od)],oq)
 FRAMES[y]=(s,dates,R)
 return s,dates,R
def precheck(save=False):
 assert 'Ran 24 tests' in (D/'TEST638_0.txt').read_text() and '\nOK\n' in (D/'TEST638_0.txt').read_text()
 entries=[];failure=[]
 for br,y in [('full',2016),('T2019',2018)]:
  raw,dates,obs=panel(y)
  data=axis(raw.loc[raw.date.dt.year<y])
  assert all((y0[d0<np.datetime64("2014-10-01")]>0).sum()>=22 for d0,y0 in data)
  for h in H:
   n=k=m=t=0;ok=[];outer=[];first=[None]*17;past=set();counts=np.zeros(17,int);feedback=[]
   for b in blocks(y)[:-1]:
    days=np.unique(raw.loc[raw.date.between(b.start_time,b.end_time),'date'].to_numpy(dtype='datetime64[D]'))
    d,r,z,count=support(data,days,h)
    if str(b)!='2014Q4':
     source=dates<days[-1]
     x,stamp,_,_=inputs(days,dates[source].copy(),obs[source].copy())
     current=[];new=[];extra=set()
     ok.append(min(n,m)>=22 and count>0)
     ready=calendar(data,days)[0]
     available=[];recent=[]
     for i,(ds,yy) in enumerate(data):
      ids=np.flatnonzero((ds>=days[0])&(ds<=days[-1]))
      usable=x[days.searchsorted(ds[ids[:-h]]),i,2]>0
      current.append(sum(usable&(yy[ids[h:]]>0)))
      labelled=usable&(yy[ids[h:]]>=0)
      new.append(int(labelled.sum()))
      extra.update(ds[ids[:-h][labelled]])
      req=ids[ready[days.searchsorted(ds[ids])]]
      req=req[req+h<len(ds)]
      j=req[yy[req+h]>=0]
      if len(j) and first[i] is None:first[i]=ds[j[0]+h]
      tag=j[(yy[j+h]>0)&(ds[j+h]<=days[-1])]
      available.append(sum(ds[tag]>first[i]) if first[i] is not None else 0)
      recent.append(sum(ds[tag]>ds[j[0]+h]) if len(j) else 0)
     outer.append(ok[-1] and min(available)>0)
     feedback.append(outer[-1] and len(past)>=22 and min(counts)>0 and min(current)>0)
     entries.append(dict(train=len(past),lowest=min(counts),current=min(current),feedback=feedback[-1],history=t,minimum=min(available),names=sum(a>0 for a in available),local=sum(a>0 for a in recent),second=outer[-1],branch=br,block=str(b),h=h,dates=n,rows=k,pairs=m,transitions=z,ready=count,active=ok[-1]))
     t+=count;past.update(extra);counts+=np.array(new)
    n+=d;k+=r;m+=z
   print('support',br,h,sum(ok),sum(outer),sum(feedback),len(ok),flush=True)
   for g in (ok,outer,feedback):
    try:gate(g)
    except ValueError:failure.append((br,h,sum(g)))
 tab=pd.DataFrame(entries).to_csv(index=False)
 if save:
  write('fullsupport',entries);write('fullbars',BARS);write('fullinput',INPUT)

 assert (D/'fullsupport638.csv').read_text()==tab
 INPUT.clear()
 print('insufficient',failure)
 if failure:raise ValueError('unsupported')
def generate(save=False,features=False,pairs=False):
 precheck()
 import run618
 capture=pd.read_csv(D/'freeze618.csv',dtype={'block':str}).set_index(['branch','block','h','rule']).sha256.to_dict()
 sup=pd.read_csv(D/'fullsupport638.csv').set_index(['branch','block','h'])
 cells=[];params=[];counts=[];feat=[];opened=[];freeze=[];duplicate={};last=None;summary=[]
 prev=pd.read_csv(D/"freeze624.csv",dtype={"block":str}).set_index(["branch","block","h","rule"]).sha256.to_dict()
 for meta,days,block,axes,pack,parent in run618.generate(False):
  br,blk=meta.values();c=days[0]
  if last!=br:
   _,dates,obs=panel(2016 if br=='full' else 2018)
   mem={h:[] for h in H};last=br
  base,stamp,win,totals=inputs(days,dates,obs)
  if save:
   print('block',br,blk,flush=True)
   cuts=[]
   for n in (1,len(days)):
    s=days[n-1]
    mark=dates<s
    a,st,ww,_=inputs(days[:n],dates[mark].copy(),obs[mark].copy())
    np.testing.assert_array_equal(a,base[:n])
    np.testing.assert_array_equal(st,stamp[:n])
    np.testing.assert_array_equal(win[:n],ww)
    cuts.append((n,a))
   for j,s in enumerate(days):
    for i,name in enumerate(NAMES):
     m,n,ok,E,V=base[j,i,:5]
     opened.append(dict(**meta,s=str(s),ticker=name,d=str(stamp[j]),start=str(win[j,0]),end=str(win[j,1]),donors=int(m),peak=int(n),active=int(ok),n=int(E),s0=int(V)))
  F={}
  for h in H:
   key=dict(**meta,h=h);path=parent[h][:,:,[0,1,2,3,5]]
   for j,r in enumerate(RULES[:5]):assert sha(path[:,:,j])==capture[br,blk,h,r]
   beta=solve(mem[h],c,key,params,cells)
   if 'Q' in blk:assert params[-1]['N']==sup.loc[(br,blk,h),'train']
   x,F[h]=predict(path,base,beta)
   if save:summary.append(dict(**key,**totals))
   feat.append(dict(**key,days=len(days),sha256=sha(x)))
   if features:yield x
   if save:
    for n,a in cuts:
     z,f=predict(path[:n],a,beta)
     np.testing.assert_array_equal(z,x[:n]);np.testing.assert_array_equal(f,F[h][:n])
   for j,r in enumerate(RULES):
    f=F[h][:,:,j];digest=sha(f)
    if j<5:assert prev[br,blk,h,r]==digest
    assert duplicate.setdefault((blk,h,r),digest)==digest
    freeze.append(dict(**key,rule=r,days=len(days),sha256=digest))
    if save and j>=5:
     ref=path[:,:,1]
     dif=(abs(f-ref)>1.e-14+1.e-10*abs(ref)).sum(0)
     for i,name in enumerate(NAMES):counts.append(dict(**key,rule=r,ticker=name,different=dif[i]))
   if save:pd.DataFrame(freeze[-21:]).to_csv(D/'freeze638.csv',mode='x' if len(freeze)==21 else 'a',header=len(freeze)==21,index=False)
   if 'Q' in blk:mem[h].append(labels(axes,days,h,x,path))
  if not features:yield meta,days,block,axes,pack,F
 assert len(freeze)==1134 and len(feat)==54
 if save:
  for tag,val in [('cells',cells),('summary',summary),('opened',opened),('features',feat),('counts',counts),('params',params),('source',INPUT)]:write(tag,val);print(tag,len(val))
  print('PASS 1134 SHA, 270 reused outputs and 36 physical cuts')
if __name__=='__main__':list(generate(True))
