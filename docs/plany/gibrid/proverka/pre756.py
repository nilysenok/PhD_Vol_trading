from core756 import *
import pandas as pd
from run711 import D,P,repo,read,INPUT,subprocess,load,seal,hashlib
card='docs/plany/gibrid/kartochki/K759_krug756.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','d9e78da71:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}756.csv'
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith(('2014','2015'))].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 if f.exists():assert buf==f.read_bytes()
 else:
  with f.open('xb') as a:a.write(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def stream():
 seal('SYNTH756.txt')
 assert (D/'TEST756_0.txt').read_text().endswith('OK\n')
 INPUT.clear()
 for br,year in [('full',2016),('T2019',2018)]:
  raw=read(year);ax=axis(raw)
  periods=[pd.Period('2014'),*pd.period_range('2015Q1',f'{year-1}Q4',freq='Q'),pd.Period(str(year))]
  for per in periods:
   s=np.unique(raw[(raw.date>=per.start_time)&(raw.date<=per.end_time)].date.to_numpy(dtype='datetime64[D]'))
   key=dict(branch=br,block=str(per))
   z=known(ax,s);sha=digest(z)
   flags=mark(z)
   for ix in [0,-1]:
    d=s[ix];prefix=[(t[t<=d],u[t<=d]) for t,u in ax]
    np.testing.assert_equal(known(prefix,np.array([d]))[0],z[ix])
   u,r=settled(ax,s,z)
   m=u[:,:,3].astype(bool)
   p=m.sum(0)
   rows=[]
   for j,k in enumerate(signals):
    active=np.any(m&flags[:,:,j],axis=1).sum()
    rows.append(dict(**key,signal=k,known=sha,settled=digest(u),**r,n=m.sum(),dates=m.any(1).sum(),names=(p>0).sum(),personal=p.min(),active=active,ready=int(active>=22 and p.min()>0)))
   yield key,s,z,u,rows
 src=D/'source636.csv'
 assert hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name in (D/'SHA636.txt').read_text()
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(src),check_exact=True)
def run():
 supp=[];gate=[];ok=True
 for *_,r in stream():supp+=r
 output('support',supp)
 t=pd.DataFrame(supp)
 for br,q in t[t.block!='2014'].groupby('branch'):
  out=q.pivot(index='block',columns='signal',values='ready')
  w=out.min(1)
  print(br,'all',w.iloc[:-1].sum(),len(w)-1,w.iloc[-1])
  ok&=bool(w.iloc[-1] and 4*w.iloc[:-1].sum()>=3*(len(w)-1))
  for k in signals:
   y=out[k].to_numpy()
   gate.append(dict(branch=br,signal=k,wins=y[:-1].sum(),outer=y[-1],passed=int(y[-1] and 4*y[:-1].sum()>=3*(len(y)-1))))
 output('gate',gate)
 print('PASS' if ok else 'STOP')
if __name__=='__main__':run()
