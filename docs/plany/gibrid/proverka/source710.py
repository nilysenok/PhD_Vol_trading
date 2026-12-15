from core708 import *
from run592 import D,P,repo,read,INPUT
from core707 import maskgrid
import pandas as pd,subprocess
card='docs/plany/gibrid/kartochki/K711_krug708.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','0bfb7f900:'+card],cwd=D)
def write(tag,entries):
 pd.DataFrame(entries).to_csv(D/(tag+'708.csv'),mode='x',index=False)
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
  t=bar.timestamp.to_numpy()
  o=bar.open.to_numpy(float);c=bar.close.to_numpy(float)
  grid=maskgrid(own,t,o,c)
  j=t.searchsorted(own[:,None]+np.arange(600,1101,10)*np.timedelta64(1,'m'))
  energy=np.full(grid.shape,np.nan)
  energy[grid]=np.log(c[j[grid]]/o[j[grid]])
  assert np.isfinite(energy[grid]).all() and not np.isfinite(energy[own==BAD]).any()
  yield own,energy,dates
