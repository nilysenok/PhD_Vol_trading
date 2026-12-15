from run789 import inputs,D,P,repo,INPUT,subprocess,load,seal,hashlib,pd
from core790 import *
import gzip
card='docs/plany/gibrid/kartochki/K793_krug790.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','a9159b7a8:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}790.csv'
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 if f.exists():assert f.read_bytes()==buf
 else:f.write_bytes(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def xp(y,br):
 path=P/f'g006/cache/K621_S01_{y}_29989b4404d294aeac5952d90bf528e9a2a3a05c6963538fec526ed7500f6fd7.gz'
 target={2016:'be3a9684fd916d7ee6dfc7a619d4ea5d0434dfebc97533fce521147df088c30f',2018:'424191585096022da89f6eb58d72c9955e2bb65b2835832e455647e7f41d1ce9'}[y]
 with gzip.open(path,'rb') as f:raw=f.read()
 assert hashlib.sha256(raw).hexdigest()==target
 data=pd.read_csv(P/'early_618/ledger.csv',usecols=['branch','block','h','rule','days','sha256'],dtype={'block':str})
 pos=0;bank={};n=0
 for r in data[(data.branch==br)&data.rule.isin(['B','XP','T','P','OR'])].itertuples():
  end=pos+r.days*17*8
  assert hashlib.sha256(raw[pos:end]).hexdigest()==r.sha256
  if r.rule=="XP":bank[r.block,r.h]=np.frombuffer(raw[pos:end],dtype='<f8').reshape(r.days,17)
  pos=end;n+=1
 assert pos==len(raw) and len(bank)==3*(4*(y-2015)+1)
 print('archive',br,n,len(bank),target,flush=True)
 return bank
def run():
 seal('SYNTH790.txt');seal('FREEZE789.txt')
 assert (D/'TEST790_0.txt').read_text().endswith('OK\n')
 INPUT.clear();detail=[];summary=[];gates=[]
 ref=load('files789.csv').set_index('branch')
 for br,year in [('full',2016),('T2019',2018)]:
  a,rec=inputs(year);X=xp(year,br)
  data=[measurements(*r) for r in rec]
  assert hashlib.sha256(np.concatenate([m for m,x in data]).tobytes()).hexdigest()==ref.at[br,'sha256']
  days=np.unique(a.date.to_numpy(dtype='datetime64[D]'))
  for period in [*pd.period_range('2015Q1',f'{year-1}Q4',freq='Q'),pd.Period(year,freq='Y')]:
   block=str(period);cut=np.datetime64(period.start_time,'D')
   s=days[(days>=cut)&(days<=np.datetime64(period.end_time,'D'))]
   for (ds,t,x,y,nm),(_,info) in zip(rec,data):
    for pivot in [s[0],s[-1]]:
     i=ds.searchsorted(pivot);j=t.searchsorted(pivot)
     assert i>=23 and ds[i-1]<pivot and t[j-1]<pivot
     left=t.searchsorted(ds[i-23])-1
     _,v=measurements(ds[i-23:i],t[left:j],x[left:j],y[i-23:i],nm)
     assert v[-1]==info[i-1]
   for h in H:
    meta=dict(branch=br,block=block,h=h);totals=[];counts=[]
    Y,v,mask=label(a,s,h)
    f=X[block,h];assert f.shape==mask.shape
    for i,((ds,_,_,y,nm),(_,info)) in enumerate(zip(rec,data)):
     j,k=ds.searchsorted(s[0]),ds.searchsorted(s[-1],side='right')
     loc=s.searchsorted(ds[j:k])
     kept=[]
     for r in range(j,k-h):
      u=loc[r-j];d=ds[r-1];t=ds[r+h]
      assert t==v[u,i] and s[u]==ds[r]
      valid=y[r+h]>0 and not (nm=='IRAO' and t==BAD)
      assert valid==mask[u,i]
      if valid and info[r-1] is not None:
       assert y[r+h]==Y[u,i]
       kept.append(response(info[r-1],d,s[u],t,f[u,i],y[r+h]))
     res=person(kept);totals.append(res);counts.append(len(kept))
     for c,(pairs,z,_) in zip(channels,res):
      detail.append(dict(**meta,ticker=nm,channel=c,origins=k-j,n=len(kept),pairs=pairs,D=z))
    out=[panel(counts,list(o)) for o in zip(*totals)]
    assert out[2][0]['D']==out[1][0]['D']+out[3][0]['D']
    assert all(v==out[1][1][d]+out[3][1][d] for d,v in out[2][1].items())
    for c,(summary0,_) in zip(channels,out):summary.append(dict(**meta,channel=c,**summary0))
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load('source636.csv'),check_exact=True)
 for (br,h,c),u in pd.DataFrame(summary).groupby(['branch','h','channel']):
  r=u.ready.to_numpy()
  d=dict(branch=br,h=h,channel=c,quarters=sum(r[:-1]),outer=r[-1])
  for k in ('raw','stable'):
   q=u[k].to_numpy()
   w=sum(q[:-1]==q[-1]) if q[-1] else 0
   d[k]=q[-1];d[k+'_wins']=w;d[k+'_pass']=q[-1] if 4*w>=3*(len(r)-1) else 0
  gates.append(d)
 for tag,x in [('detail',detail),('summary',summary),('gate',gates)]:output(tag,x)
 print('PASS')
if __name__=='__main__':run()
