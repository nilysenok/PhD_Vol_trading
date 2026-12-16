from run789 import inputs,D,P,repo,pd,subprocess,hashlib,seal,load,INPUT,digest
from core811 import *
card='docs/plany/gibrid/kartochki/K814_krug811.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','f9820f1f7:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}811.csv'
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 if f.exists():assert f.read_bytes()==buf
 else:f.write_bytes(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def ohlcv(y,records):
 inv=pd.read_csv(P/'g006/personal/INPUT_AUDIT.csv').set_index(['source_id','block','ticker'])
 def ref(path):
  a=pd.read_csv(path);return a[a.end==f'{y}-12-31'].set_index('ticker').sort_index()
 source=ref(D/'early_530/sources.csv')
 pd.testing.assert_frame_equal(source,ref(P/'deep_530/sources.csv'),check_exact=True)
 a558=ref(P/'g006/parts/a558/sources.csv')
 series=[]
 for d,t,p,_,name in records:
  path=repo.parent/'PhD_Vol_trading_gl3v_xgb/moex_discovery/data/dataset_final/01_stocks/candles_10m'/(name+'.parquet')
  fields=['timestamp','open','high','low','close','volume']
  a=pd.read_parquet(path,columns=fields,filters=filters(y)).sort_values('timestamp').reset_index(drop=True)
  assert a.timestamp.dt.year.between(2014,y).all() and a.timestamp.is_unique
  assert digest(a[['timestamp','open','close']])==a558.loc[name,'sha256']
  np.testing.assert_equal(t,a.timestamp.to_numpy());np.testing.assert_equal(p,a.close.to_numpy())
  b=a.astype({k:'float64' for k in fields[1:]})
  b['timestamp']=b.timestamp.astype('datetime64[ns]')
  b.insert(0,'ticker',name)
  assert len(b)==source.loc[name,'rows'] and digest(b)==source.loc[name,'sha256']
  for key,lo,hi in [('A',2014,2016),('B',2016,2017),('C',2014,2018),('D',2018,2019)]:
   if hi>y+1:continue
   v=b[b.timestamp.dt.year.between(lo,hi-1)]
   old=inv.loc[('S02',key,name)]
   assert len(v)==old.rows and digest(v)==old.sha256_normalized
  series.append((d,t,b[fields[1:]].to_numpy()))
 print('PASS OHLCV',y,len(series),flush=True)
 return series
def history():
 seal('SYNTH811.txt')
 assert (D/'TEST811_0.txt').read_text().endswith('OK\n')
 prev=None;INPUT.clear()
 ref=load(D/'source636.csv')
 for br,y in [('full',2016),('T2019',2018)]:
  raw,rec=inputs(y)
  pd.testing.assert_frame_equal(pd.DataFrame(INPUT),ref.iloc[:len(INPUT)],check_exact=True)
  data=ohlcv(y,rec)
  book=[bank(*r) for r in data]
  if prev:
   for (d,a),(t,b) in zip(book,prev):
    np.testing.assert_equal(d[:len(t)],t);np.testing.assert_equal(a[:len(t)],b)
  prev=book
  days=np.unique(raw.date.to_numpy(dtype='datetime64[D]'))
  for period in [*pd.period_range('2015Q1',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]:
   s=days[(days>=np.datetime64(period.start_time,'D'))&(days<=np.datetime64(period.end_time,'D'))]
   z=panel(s,book)
   for k in [0,-1]:
    def past(d,t,x):
     i=d.searchsorted(s[k]);j=t.searchsorted(s[k])
     return bank(d[:i],t[:j],x[:j])
    np.testing.assert_equal(z[k],panel(s[[k]],[past(*r) for r in data])[0])
   yield dict(branch=br,block=str(period)),s,z
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),ref,check_exact=True)
def run():
 detail=[];blocks=[];gate=[]
 for meta,s,z in history():
  vals=[stats(z[:,:,k::3]) for k in range(3)]
  hits=np.logical_and.reduce([flags(a) for a in vals]).sum(0)
  for i,name in enumerate(NAMES):
   for j,t in enumerate(vals):
    assert sum(t[k][i] for k in cats)==len(s)*len(range(j,49,3))
    detail.append(dict(**meta,ticker=name,phase=j,days=len(s),**{k:v[i] for k,v in t.items()}))
  blocks.append(dict(**meta,days=len(s),sha256=hashlib.sha256(z.tobytes()).hexdigest(),**dict(zip('OST',hits))))
 for br,g in pd.DataFrame(blocks).groupby('branch'):
  for k in 'OST':
   a=g[k].to_numpy()==17
   gate.append(dict(branch=br,channel=k,wins=sum(a[:-1]),outer=int(a[-1]),passed=int(a[-1] and sum(a[:-1])*4>=3*(len(a)-1))))
 assert (len(detail),len(blocks),len(gate))==(918,18,6)
 for tag,rec in [('detail',detail),('blocks',blocks),('gate',gate)]:output(tag,rec)
 print('PASS')
if __name__=='__main__':run()
