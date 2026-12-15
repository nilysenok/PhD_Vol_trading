from core744 import *
from run711 import D,P,repo,read,INPUT,subprocess,load,seal,hashlib,pd
card='docs/plany/gibrid/kartochki/K747_krug744.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','a180c20f0:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}744.csv'
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 if f.exists():assert buf==f.read_bytes()
 else:
  with f.open('xb') as a:a.write(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def stream():
 seal('SYNTH744.txt')
 assert '\nOK\n' in (D/'TEST744_0.txt').read_text()
 INPUT.clear()
 for br,y in [('full',2016),('T2019',2018)]:
  raw=read(y)[['ticker','date']].copy()
  if br=='full':prev=raw
  else:pd.testing.assert_frame_equal(prev,raw[raw.date.dt.year<=2016].reset_index(drop=True),check_exact=True)
  cal=[raw.loc[raw.ticker==i,'date'].to_numpy(dtype='datetime64[D]').astype(int) for i in NAMES]
  union=np.unique(np.concatenate(cal))
  for period in [*pd.period_range('2015Q1',f'{y-1}Q4',freq='Q'),pd.Period(str(y))]:
   cut=int(np.datetime64(period.start_time,'D').astype(int))
   end=int(np.datetime64(period.end_time,'D').astype(int))
   s=union[(union>=cut)&(union<=end)]
   assert len(s) and cut>union[0]
   yield dict(branch=br,block=str(period)),cal,s,cut
 src=D/'source636.csv'
 assert hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name in (D/'SHA636.txt').read_text()
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(src),check_exact=True)
def run():
 supp=[]
 for key,cal,s,cut in stream():
  for h in H:
   rec,a=calendar(cal,s,cut,h)
   assert (a[:,-1]<=s[-1]).all() and (a[:,-1]>s[a[:,0]]).all()
   supp.append(dict(**key,h=h,**rec))
 output('support',supp)
 for (br,h),q in pd.DataFrame(supp).groupby(['branch','h']):
  ok=q.active.to_numpy()
  print(br,h,ok[:-1].sum(),len(ok)-1,ok[-1],q.train.min(),q.personal.min())
  assert 4*ok[:-1].sum()>=3*(len(ok)-1) and ok[-1]
 print('PASS')
if __name__=='__main__':run()
