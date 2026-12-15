from run592 import D,P,repo,read,sha,pd,INPUT
from core661 import *
import hashlib
FRAMES={};BARS=[]
def digest(x):
 return hashlib.sha256(pd.util.hash_pandas_object(x,index=False).to_numpy().tobytes()).hexdigest()
def audit(bars):
 c=bars.close
 r=np.log(c/c.shift()).iloc[1:]
 dt=bars.timestamp.dt.normalize().iloc[1:]
 q=(r*r).groupby(dt).sum()
 z=(r*r.shift()).abs().where(dt==dt.shift(),0.)
 bv=z.groupby(dt).sum()*(np.pi/2)
 j=(q-bv).clip(lower=0.)
 return pd.DataFrame(dict(rv=q,jump=j,bv=bv,c=q-j)).rename_axis('date').reset_index()
def panel(y):
 assert y in (2016,2018)
 if y in FRAMES:return FRAMES[y]
 s=read(y);end=f'{y}-12-31'
 dates=np.unique(s.date.to_numpy(dtype='datetime64[D]'))
 ref=pd.read_csv(P/'g006/parts/a558/sources.csv');ref=ref[ref.end==end].set_index('ticker')
 path=repo.parent/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
 cond=[('date','>=',pd.Timestamp(2014,1,1)),('date','<',pd.Timestamp(y+1,1,1)),('ticker','in',list(NAMES))]
 src=pd.read_parquet(path,columns=['ticker','date','rv','jump','bv'],filters=cond).sort_values(['ticker','date']).reset_index(drop=True)
 data=np.zeros((len(dates),17,19));detail=np.zeros((len(dates),17,15));allbars=[]
 cond=[('timestamp','>=',pd.Timestamp(2014,1,1)),('timestamp','<',pd.Timestamp(y+1,1,1))]
 for i,name in enumerate(NAMES):
  sub=src[src.ticker==name]
  path=repo.parent/'PhD_Vol_trading_gl3v_xgb/moex_discovery/data/dataset_final/01_stocks/candles_10m'/(name+'.parquet')
  bar=pd.read_parquet(path,columns=['timestamp','open','close'],filters=cond).sort_values('timestamp').reset_index(drop=True)
  cap=digest(bar);rec=ref.loc[name]
  assert cap==rec.sha256 and len(bar)==rec.rows and digest(sub)==rec.source_sha
  a=audit(bar);derived=digest(a)
  assert derived==rec.derived_sha,(name,derived,rec.derived_sha,a.dtypes)
  ts,op,p=bar.timestamp.to_numpy(),bar.open.to_numpy(float),bar.close.to_numpy(float)
  allbars.append((ts,op,p))
  d,r=trace(ts,op,p)
  days,starts=np.unique(d,return_index=True)
  np.testing.assert_array_equal(days,sub.date.to_numpy(dtype='datetime64[D]'))
  np.testing.assert_array_equal(days,a.date.to_numpy(dtype='datetime64[D]'))
  pos=dates.searchsorted(days)
  for j in pos:
   c0=max(0,np.searchsorted(ts,dates[j])-1)
   stop=np.searchsorted(ts,dates[j]+np.timedelta64(1,'D'))
   data[j,i],detail[j,i]=build(ts[c0:stop],op[c0:stop],p[c0:stop],name=='IRAO' and dates[j]==BAD)
  calc=detail[pos,i,1:4]
  y0=sub[['rv','bv','jump']].to_numpy()
  np.testing.assert_allclose(calc,y0,atol=1.e-14,rtol=1.e-10)
  np.testing.assert_array_equal(calc[:,2]>0,y0[:,2]>0)
  np.testing.assert_array_equal(a[['rv','bv','jump']].to_numpy(),y0)
  BARS.append(dict(year=y,ticker=name,n=len(bar),days=len(days),sha256=cap,source_sha=digest(sub),derived_sha=derived,max_error=abs(calc-y0).max()))
 if y==2018 and 2016 in FRAMES:
  _,od,prior=FRAMES[2016]
  np.testing.assert_array_equal(dates[:len(od)],od)
  np.testing.assert_array_equal(data[:len(od)],prior[0])
  np.testing.assert_array_equal(detail[:len(od)],prior[1])
 FRAMES[y]=(s,dates,(data,detail,allbars))
 return FRAMES[y]
