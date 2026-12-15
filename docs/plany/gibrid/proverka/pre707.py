from core707 import *
from run592 import D,P,repo,read,INPUT,axis
import pandas as pd,subprocess
card='docs/plany/gibrid/kartochki/K710_krug707.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','bc207d50b:'+card],cwd=D)
def write(tag,entries):
 pd.DataFrame(entries).to_csv(D/(tag+'707.csv'),mode='x',index=False)
FRAMES={};BARS=[]
def maskgrid(dates,personal,t,op,close):
 import core707
 g=core707.maskgrid(dates,t,op,close)
 g[~np.isin(dates,personal)]=False
 return g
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
  mat.append(maskgrid(dates,own,bar.timestamp.to_numpy(),bar.open.to_numpy(float),bar.close.to_numpy(float)))
 R=np.stack(mat,axis=1)
 if y==2018 and 2016 in FRAMES:
  _,od,oq=FRAMES[2016]
  np.testing.assert_array_equal(dates[:len(od)],od)
  np.testing.assert_array_equal(R[:len(od)],oq)
 FRAMES[y]=(s,dates,R)
 return s,dates,R
def run():
 subprocess.run(['shasum','-a','256','-c','SYNTH707.txt'],cwd=D,check=True)
 assert '\nOK\n' in (D/'TEST707_0.txt').read_text()
 counts=[];rows=[]
 for branch,y in [('full',2016),('T2019',2018)]:
  raw,calendar,g=panel(y)
  days=calendar[calendar>=np.datetime64('2015-01-01')]
  ax=axis(raw)
  personal=[d for d,r in ax]
  grids=[g[calendar.searchsorted(d),i] for i,d in enumerate(personal)]
  flags=np.stack([statuses(d,grids[i],r,days) for i,(d,r) in enumerate(ax)],axis=1)
  for year in range(2015,y+1):
   low=np.datetime64(f'{year}-01-01');high=np.datetime64(f'{year+1}-01-01')
   ok=(days>=low)&(days<high)
   for i,name in enumerate(NAMES):
    d=personal[i]
    sel=(d>=low)&(d<high)
    counts.append(annual(dict(branch=branch,year=year),name,days[ok],d[sel],grids[i][sel],flags[ok,i]))
  for b in [*pd.period_range('2015Q1',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]:
   cut=np.datetime64(b.start_time,'D');end=np.datetime64(b.end_time,'D')+1
   current=np.flatnonzero((days>=cut)&(days<end))
   for j in current[[0,-1]]:
    for i,(d,r) in enumerate(ax):
     ok=d<days[j]
     np.testing.assert_equal(flags[j,i],statuses(d[ok],grids[i][ok],r[ok],[days[j]])[0])
   prior=[d[d<cut] for d in personal]
   result=blocks(dict(branch=branch,block=str(b)),days,prior,flags,cut,end)
   rows.extend(result)
   print(branch,b,'physical OK',flush=True)
 for tag,x in [('source',INPUT),('bars',BARS)]:
  ref=(D/(tag+'636.csv'))
  assert hashlib.sha256(ref.read_bytes()).hexdigest()+'  '+ref.name in (D/'SHA636.txt').read_text()
  assert pd.DataFrame(x).to_csv(index=False).encode()==ref.read_bytes()
  print('PASS',tag,len(x))
 assert len(counts)==102 and len(rows)==1836
 checks=gate(rows)
 for tag,x in [('annual',counts),('support',rows),('gate',checks)]:write(tag,x)
 print(pd.DataFrame(checks).to_string(index=False))
 print('PASS' if all(x['passed'] for x in checks if x['mode']=='L') else 'STOP')
if __name__=='__main__':run()
