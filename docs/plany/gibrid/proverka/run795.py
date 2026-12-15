from core795 import *
from run592 import D,repo,P,INPUT,read,pd,subprocess,hashlib
card='docs/plany/gibrid/kartochki/K798_krug795.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','63a5da89d:'+card],cwd=D)
def seal(name):subprocess.run(['shasum','-a','256','-c',name],cwd=D,check=True)
def output(tag,rec):
 f=D/f'{tag}795.csv'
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
 seal('SYNTH795.txt')
 assert (D/'TEST795_0.txt').read_text().endswith('OK\n')
 prev=None;INPUT.clear()
 ref=pd.read_csv(D/'source636.csv')
 for br,y in [('full',2016),('T2019',2018)]:
  raw=read(y)
  pd.testing.assert_frame_equal(pd.DataFrame(INPUT),ref.iloc[:len(INPUT)],check_exact=True)
  d,u=calendar(raw)
  if prev:
   dd,uu=prev;np.testing.assert_equal(dd,d[:len(dd)]);np.testing.assert_equal(uu,u[:len(dd)])
  prev=d,u
  s=d[d>=np.datetime64('2015-01-01')]
  z=make(d,u,s)
  for i in range(17):
   v=u.copy();v[:,i]=-1
   np.testing.assert_equal(z[:,i,3:],make(d,v,s)[:,i,3:])
  used=np.unique(d[d.searchsorted(s)[:,None]-np.arange(1,24)])
  info=dict(branch=br,days=len(used),single=(((u[d.searchsorted(used)]>=0).sum(1))==1).sum())
  for p in [*pd.period_range('2015Q1',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]:
   mask=(s>=np.datetime64(p.start_time,'D'))&(s<=np.datetime64(p.end_time,'D'))
   dates=s[mask];a=z[mask]
   for k in [0,-1]:
    day=dates[k]
    ds,m=calendar(raw[raw.date<pd.Timestamp(day)])
    np.testing.assert_equal(make(ds,m,np.array([day]))[0],a[k])
   yield dict(branch=br,block=str(p)),info,dates,a
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),ref,check_exact=True)
def run():
 dates={};detail=[];blocks=[];gate=[]
 for meta,info,s,z in history():
  dates[meta['branch']]=info
  flags=np.zeros(3,int)
  for i,nm in enumerate(NAMES):
   row,f=personal(z[:,i]);flags+=f
   detail.append(dict(**meta,ticker=nm,**row))
  blocks.append(dict(**meta,days=len(s),sha256=hashlib.sha256(z.tobytes()).hexdigest(),**dict(zip('ACT',flags))))
 for br,g in pd.DataFrame(blocks).groupby('branch'):
  for k in 'ACT':
   a=g[k].to_numpy()==17
   gate.append(dict(branch=br,channel=k,wins=sum(a[:-1]),outer=int(a[-1]),passed=int(a[-1] and sum(a[:-1])*4>=3*(len(a)-1) and dates[br]['single']==0)))
 for tag,rec in [('detail',detail),('blocks',blocks),('dates',list(dates.values())),('gate',gate)]:output(tag,rec)
 print('PASS')
if __name__=='__main__':run()
