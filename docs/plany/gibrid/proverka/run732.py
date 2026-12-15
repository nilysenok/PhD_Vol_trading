from run592 import D,P,repo,read,INPUT
from core732 import *
import hashlib
import pandas as pd,subprocess
card='docs/plany/gibrid/kartochki/K735_krug732.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','4a7b6c221:'+card],cwd=D)
def write(tag,entries):
 pd.DataFrame(entries).to_csv(D/(tag+'732.csv'),mode='x',index=False)
BARS=[]
def digest(x):
 return hashlib.sha256(pd.util.hash_pandas_object(x,index=False).to_numpy().tobytes()).hexdigest()
def panel(y):
 assert y in (2016,2018)
 s=read(y)[["ticker","date"]].copy();end=f'{y}-12-31'
 dates=np.unique(s.date.to_numpy(dtype='datetime64[D]'))
 ref=pd.read_csv(P/'g006/parts/a558/sources.csv');ref=ref[ref.end==end].set_index('ticker')
 older=pd.read_csv(P/'deep_530/sources.csv').set_index(['end','ticker'])
 k590=pd.read_csv(D/'early_590_checked/bar_sources.csv').set_index(['end','ticker'])
 inv=pd.read_csv(P/'g006/personal/INPUT_AUDIT.csv').set_index(['source_id','block','ticker'])
 cols=['timestamp','open','high','low','close','volume']
 cond=[('timestamp','>=',pd.Timestamp(2014,1,1)),('timestamp','<',pd.Timestamp(y+1,1,1))]
 for i,name in enumerate(NAMES):
  path=repo.parent/'PhD_Vol_trading_gl3v_xgb/moex_discovery/data/dataset_final/01_stocks/candles_10m'/(name+'.parquet')
  bar=pd.read_parquet(path,columns=cols,filters=cond).reset_index(drop=True)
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
  t=bar.timestamp.to_numpy()
  c=bar.close.to_numpy(float)
  yield own,grid(own,t,c),dates
def collect(y):
 own=[];box=None
 for i,(ds,b,cal) in enumerate(panel(y)):
  if box is None:box=np.full((len(cal),17,51),np.nan)
  box[cal.searchsorted(ds),i]=b
  own.append(ds)
 return cal,box,own
def inspect(cal,box,own,p):
 days=cal[(cal>=np.datetime64(p.start_time,'D'))&(cal<=np.datetime64(p.end_time,'D'))]
 w=inquire(cal,box,own,days)
 for k in (0,-1):
  d=days[k];sel=cal<d
  z=inquire(cal[sel],box[sel],[a[a<d] for a in own],days[[k]])
  for a,b in zip(w,z):np.testing.assert_equal(a[[k]],b)
 return days,w
def run():
 subprocess.run(['shasum','-a','256','-c','SYNTH732.txt'],cwd=D,check=True)
 assert '\nOK\n' in (D/'TEST732_0.txt').read_text()
 coverage=[];slots=[];masks=[];summary=[];gate=[]
 for branch,y in [('full',2016),('T2019',2018)]:
  cal,box,own=collect(y)
  periods=[*pd.period_range('2015Q1',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]
  for p in periods:
   key=dict(branch=branch,block=str(p))
   days,(dates,codes,counts,values,four)=inspect(cal,box,own,p)
   hashmask=hashlib.sha256(codes.astype('<u4').tobytes()).hexdigest()
   masks.append(dict(**key,sha256=hashmask))
   print(key,hashmask,flush=True)
   for i,name in enumerate(NAMES):
    sub=dict(**key,ticker=name)
    d=dates[:,i];code=codes[:,i]
    use=(code>0).any(1);shared=np.isfinite(four[:,i,0])
    assert np.all(~shared|use)
    assert np.array_equal(use,np.isfinite(values[:,i,0]))
    coverage.append(dict(**sub,requests=len(d),ready=use.sum(),dates=len(np.unique(d[use])),**dict(zip('six twelve market zeroQ zeroE'.split(),counts[:,i].sum(0)))))
    uniq=np.unique(d,return_index=True)[1]
    for k,j in enumerate(code[uniq].T):
     bits=j[j>0]
     ct=np.array([bin(x).count('1') for x in bits])
     _,n=np.unique(bits,return_counts=True)
     slots.append(dict(**sub,k=k,count=len(ct),minimum=ct.min() if len(ct) else None,maximum=ct.max() if len(ct) else None,sets=len(n),single=(n==1).sum()))
    for part in PARTS+(['unique'] if str(p)==str(y) else []):
     idx=use if part=='all' else uniq[use[uniq]] if part=='unique' else shared
     x=(four if part=='four' else values)[idx,i]
     means=x.mean(0) if len(x) else np.full(len(SIG),np.nan)
     summary.append(dict(**sub,part=part,ready=len(x),dates=len(np.unique(d[idx])),**dict(zip(SIG,means))))
  tab=pd.DataFrame(summary)
  for part in PARTS:
   for label,(j,sgn) in DIRECTION.items():
    check=[]
    for p in periods:
     b=tab[(tab.part==part)&(tab.branch==branch)&(tab.block==str(p))]
     assert len(b)==17
     score=b[SIG[j]].to_numpy()*sgn
     check.append(int(b.dates.min()>=2 and (score>1.e-12).sum()>=9 and score.mean()>1.e-12))
    n=len(periods)-1;wins=sum(check[:-1])
    gate.append(dict(branch=branch,part=part,signal=label,n=n,wins=wins,outer=check[-1],passed=int(4*wins>=3*n and check[-1])))
 for tag,x in [('source',INPUT),('bars',BARS)]:
  ref=(D/(tag+'636.csv'))
  assert hashlib.sha256(ref.read_bytes()).hexdigest()+'  '+ref.name in (D/'SHA636.txt').read_text()
  assert pd.DataFrame(x).to_csv(index=False).encode()==ref.read_bytes()
  print('PASS',tag,len(x))
 for name,obj in [('coverage',coverage),('slots',slots),('masks',masks),('summary',summary),('gate',gate)]:
  f=D/(name+'732.csv')
  if f.exists():assert pd.DataFrame(obj).to_csv(index=False).encode()==f.read_bytes()
  else:write(name,obj)
 print(pd.DataFrame(gate))
 print('PASS')
if __name__=='__main__':run()
