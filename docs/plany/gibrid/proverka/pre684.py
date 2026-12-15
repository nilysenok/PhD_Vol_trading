from core684 import *
from run592 import D,repo,read,sha,INPUT,subprocess
import hashlib
card='docs/plany/gibrid/kartochki/K687_krug684.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','c4390da25:'+card],cwd=D)
assert 'Ran 4 tests' in (D/'TEST684_0.txt').read_text() and '\nOK\n' in (D/'TEST684_0.txt').read_text()
key=['branch','block','h','ticker']
def graphs():
 first=None
 for branch,y in [('full',2016),('T2019',2018)]:
  raw=read(y)
  if first is None:first=raw
  else:pd.testing.assert_frame_equal(first,raw[raw.date.dt.year<=2016].reset_index(drop=True),check_exact=True)
  full=panel(raw)
  for t in [*pd.period_range('2015Q1',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]:
   sub=panel(raw[raw.date<t.start_time])
   cut=len(sub.d)
   for h in H:
    meta=dict(branch=branch,block=str(t),h=h)
    data,x,z,v=design(sub,cut,h)
    ref,X,Z,V=design(full,cut,h)
    for a,b in zip(data,ref):
     for k in ['s','v','x','d','y']:np.testing.assert_equal(getattr(a,k),getattr(b,k))
    for a,b in [(X,x),(Z,z),(V,v)]:np.testing.assert_equal(a,b)
    assert (sub.d[v]<t.start_time.to_datetime64()).all()
    info=dict(**meta,start=str(sub.d[v[0]]),end=str(sub.d[v[-1]]),days=len(v),x=sha(x),y=sha(z),dates=sha(sub.d[v].astype('i8')))
    cache=initial(x,z,info)
    yield meta,data,x,z,cache,info
def check():
 graph=D/'graph683.csv'
 assert hashlib.sha256(graph.read_bytes()).hexdigest()=='45aa09aee35967603df5492b62031fbdb4574607ffcd390790f08f2382bd122a'
 fields='n high M W z Y Al Au Aa'.split()
 prev=pd.read_csv(graph,usecols=key+fields,dtype={'block':str},float_precision='round_trip').set_index(key).sort_index()
 rows=[];stats=[]
 for meta,data,x,z,cache,info in graphs():
  stats.append(info)
  for t,n,b in zip(data,NAMES,cache[-1]):
   rows.append(dict(**meta,ticker=n,**dict(zip(fields,[len(t.s),t.high,*t.mu,t.base,*b[3:]]))))
 for name,records in [('base',rows),('source',INPUT),('cuts',stats)]:pd.DataFrame(records).to_csv(D/(name+'684.csv'),index=False,mode='x')
 own=pd.DataFrame(rows).set_index(key).sort_index()
 assert prev.index.equals(own.index) and own.index.is_unique and len(own)==918
 for col in fields:
  dif=abs(prev[col]-own[col])
  print(col,len(dif),dif.max())
  assert (dif<=(0 if col in ['n','high'] else 1.e-9*(1+abs(prev[col])))).all()
 print('PASS 54 cuts, 918 rows')
if __name__=='__main__':check()
