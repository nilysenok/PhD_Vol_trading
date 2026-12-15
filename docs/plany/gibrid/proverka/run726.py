from math import fsum
from core726 import *
import hashlib
from run592 import axis,D,P,repo,read,pd,subprocess,INPUT
from pre713 import load,periods
import gzip
card='docs/plany/gibrid/kartochki/K729_krug726.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','84c18e64e:'+card],cwd=D)
def frozen(tag):subprocess.run(['shasum','-a','256','-c',tag],cwd=D,check=True)
def source(y,br):
 path=P/f'g006/cache/K621_S01_{y}_29989b4404d294aeac5952d90bf528e9a2a3a05c6963538fec526ed7500f6fd7.gz'
 target={2016:'be3a9684fd916d7ee6dfc7a619d4ea5d0434dfebc97533fce521147df088c30f',2018:'424191585096022da89f6eb58d72c9955e2bb65b2835832e455647e7f41d1ce9'}[y]
 with gzip.open(path,'rb') as f:raw=f.read()
 assert hashlib.sha256(raw).hexdigest()==target
 data=pd.read_csv(P/'early_618/ledger.csv',usecols=['branch','block','h','rule','days','sha256'],dtype={'block':str})
 pos=0;bank={};n=0
 for r in data[(data.branch==br)&data.rule.isin(['B','XP','T','P','OR'])].itertuples():
  end=pos+r.days*17*8
  assert hashlib.sha256(raw[pos:end]).hexdigest()==r.sha256
  if r.rule=='XP':bank[r.block,r.h]=np.frombuffer(raw[pos:end],dtype='<f8').reshape(r.days,17)
  pos=end;n+=1
 assert pos==len(raw) and len(bank)==3*len(periods(y))
 print('archive',br,n,len(bank),target,flush=True)
 raw=read(y)
 a=[(t,raw.loc[raw.ticker==i,'rv'].to_numpy(float)) for i,(t,_) in zip(NAMES,axis(raw))]
 days=np.unique(np.concatenate([t[t>=np.datetime64('2015-01-01')] for t,v in a]))
 seq=[]
 for period in periods(y):
  d=days[(days>=np.datetime64(period.start_time,'D'))&(days<=np.datetime64(period.end_time,'D'))]
  F=np.stack([bank[str(period),h] for h in H],axis=2)
  assert len(d)==len(F);seq.append(F)
 return a,days,np.concatenate(seq)
def run():
 frozen('SYNTH726.txt')
 assert '\nOK\n' in (D/'TEST726_0.txt').read_text()
 ref=pd.read_csv(D/'ledger618.csv',usecols=['branch','block','h','rule','n','zeros','days'],dtype={'block':str})
 ref=ref[ref.rule=='XP'].set_index(['branch','block','h'])
 summaries=[];aux=[];cal=[];law=theta()
 for br,year in [('full',2016),('T2019',2018)]:
  axis0,dates,xp=source(year,br)
  for b in periods(year):
   begin=np.datetime64(b.start_time,'D');end=np.datetime64(b.end_time,'D')
   use=(dates>=begin)&(dates<=end);now=dates[use]
   for j,h in enumerate(H):
    tag=dict(branch=br,block=str(b),h=h);data=[];n=zeros=0
    for i,(name,(d,y)) in enumerate(zip(NAMES,axis0)):
     f=xp[use,i,j]
     obs=observations(d,y,now,f,h,name)
     cropped=observations(d[d<=end],y[d<=end],now,f,h,name)
     for x,z in zip(obs,cropped):np.testing.assert_equal(x,z)
     data.append(obs)
     s,v,r,t=obs;a=r>0
     if name=='IRAO' and str(b)=='2015Q1':print(tag,name,len(r),int(a.sum()),int((r==0).sum()),'20 Jan',r[v==BAD])
     n+=int(a.sum());zeros+=int((r==0).sum())
     assert a.sum()>=2
     cal.append(dict(**tag,ticker=name,first_s=str(s[a][0]),last_s=str(s[a][-1]),first_v=str(v[a][0]),last_v=str(v[a][-1])))
     if 'Q' in str(b):continue
     for dim,labels in [('month',s.astype('datetime64[M]').astype(str)),('t',t.astype(str))]:
      for k in np.unique(labels):
       q=r[labels==k]
       if (q>0).any():aux.append(dict(**tag,ticker=name,axis=dim,key=k,n=int((q>0).sum()),zeros=int((q==0).sum()),**dict(zip(fields,single(q[q>0])))))
    valid=ref.loc[br,str(b),h]
    assert (n,zeros,len(now))==(valid.n,valid.zeros,valid.days)
    z,bounds,grid,pool=estimates(data)
    for i,name in enumerate((*NAMES,'ALL')):
     nn=n if i==17 else int((data[i][2]>0).sum())
     zero=zeros if i==17 else int((data[i][2]==0).sum())
     mm={k+suffix:bounds[i,l,j] for l,suffix in enumerate(['min','max']) for j,k in enumerate('ABH')}
     summaries.append(dict(**tag,ticker=name,n=nn,zeros=zero,**dict(zip(fields,z[i])),**mm))
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(D/'source636.csv'),check_exact=True)
 ds=pd.DataFrame(summaries)
 g=evidence(ds,law)
 for tag,x in [('summary',ds),('theory',law),('gate',g),('groups',aux),('calendar',cal)]:
  print(tag,len(x))
  pd.DataFrame(x).to_csv(D/(tag+'726.csv'),mode='x',index=False)
 print(pd.DataFrame(law))
 print(ds.groupby('branch').zeros.sum())
 print(pd.DataFrame(g).query('passed==1').to_string(index=False))
 print('PASS')
if __name__=='__main__':run()
