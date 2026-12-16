from run811 import *
from core813 import *
card='docs/plany/gibrid/kartochki/K816_krug813.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','e9ac20e61:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}813.csv'
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 if f.exists():assert f.read_bytes()==buf
 else:f.write_bytes(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def history():
 seal('SYNTH813.txt')
 assert (D/'TEST813_0.txt').read_text().endswith('OK\n')
 prev=None;INPUT.clear()
 ref=load(D/'source636.csv')
 for br,y in [('full',2016),('T2019',2018)]:
  raw,rec=inputs(y)
  pd.testing.assert_frame_equal(pd.DataFrame(INPUT),ref.iloc[:len(INPUT)],check_exact=True)
  geom.cache_clear()
  data=[(d,t,x[:,:4]) for d,t,x in ohlcv(y,rec)]
  book=[bars(*r) for r in data]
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
     return bars(d[:i],t[:j],x[:j])
    np.testing.assert_equal(z[k],panel(s[[k]],[past(*r) for r in data])[0])
   yield dict(branch=br,block=str(period)),s,z
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),ref,check_exact=True)

def run():
 detail=[];blocks=[];gate=[]
 for meta,s,z in history():
  assert z.shape==(len(s),17,24)
  hits=np.zeros(3,int)
  for i,name in enumerate(NAMES):
   vals,passed=summary(z[:,i])
   hits+=passed
   detail.append(dict(**meta,ticker=name,**vals))
  blocks.append(dict(**meta,days=len(s),sha256=hashlib.sha256(z.tobytes()).hexdigest(),**dict(zip('XLT',hits))))
 for br,g in pd.DataFrame(blocks).groupby('branch'):
  for k in 'XLT':
   a=g[k].to_numpy()==17
   gate.append(dict(branch=br,channel=k,wins=sum(a[:-1]),outer=int(a[-1]),passed=int(a[-1] and sum(a[:-1])*4>=3*(len(a)-1))))
 assert (len(detail),len(blocks),len(gate))==(306,18,6)
 for tag,rec in [('detail',detail),('blocks',blocks),('gate',gate)]:output(tag,rec)
 print('PASS')
if __name__=='__main__':run()
