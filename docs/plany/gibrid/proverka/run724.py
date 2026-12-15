from math import fsum
from core724 import *
from run592 import axis,D,P,repo,read,pd,subprocess,INPUT
from pre713 import load,periods
import gzip
card='docs/plany/gibrid/kartochki/K727_krug724.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','2eebea260:'+card],cwd=D)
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
 a=axis(read(y));days=np.unique(np.concatenate([t[t>=np.datetime64('2015-01-01')] for t,v in a]))
 seq=[]
 for period in periods(y):
  d=days[(days>=np.datetime64(period.start_time,'D'))&(days<=np.datetime64(period.end_time,'D'))]
  F=np.stack([bank[str(period),h] for h in H],axis=2)
  assert len(d)==len(F);seq.append(F)
 return a,days,np.concatenate(seq)
def coverage(br,ax,days,y,h,data,ok,V):
 rows=[];gates=[];asyncs,change=data[-2:]
 for period in periods(y):
  start=np.datetime64(period.start_time,'D');end=np.datetime64(period.end_time,'D')
  now=(days>=start)&(days<=end)
  d=labels(days,[t for t,v in ax],start)[:,:,H.index(h)]
  for k,key in enumerate(CH):
   eligible=ok[:,:,k]
   active=eligible&(sign(V[:,:,k,0])!=0)
   maturity=active[:len(d)]&~np.isnat(d)
   nv=len(np.unique(d[maturity]));nu=maturity.any(1).sum()
   for i,name in enumerate(NAMES):
    use=now&eligible[:,i];n=int(use.sum())
    hist=int(maturity[:,i].sum())
    val=V[use,i,k];x=val[:,0]
    row=dict(branch=br,block=str(period),h=h,signal=key,ticker=name,requests=now.sum(),ready=n,active=(sign(x)!=0).sum(),positive=(sign(x)>0).sum(),stable=int(val[:,4].sum()),opposite=int(val[:,5].sum()),degenerate=int(val[:,6].sum()),impact=val[:,3].max() if n else None,mean=fsum(x)/n if n else None,absolute=fsum(abs(x))/n if n else None,peer_u=int(data[5][use,i].sum()) if k==2 else 0,async_u=int(asyncs[use,i].sum()) if k==2 else 0,composition=int(change[use,i].sum()) if k==2 else 0,distinct=int((abs(x-V[use,i,0,0])>EPS).sum()) if k==2 else 0,training=hist,origins=nu,targets=nv)
    rows.append(row)
   gates.append(dict(branch=br,block=str(period),h=h,signal=key,allowed=int(min(nu,nv)>=22 and maturity.sum(0).min()>=2 and active[now].sum(0).min()>=1)))
 return rows,gates
def gate(steps):
 out=[]
 for (br,h,ch),g in pd.DataFrame(steps).groupby(['branch','h','signal']):
  v=g.allowed.values;n=len(v)-1;w=v[:-1].sum()
  out.append(dict(branch=br,h=h,signal=ch,n=n,wins=w,outer=v[-1],passed=int(v[-1] and 4*w>=3*n)))
 return out
def matrix(data,ok,V,C):
 date,u,p,m,bits,asyn,personal,change=data
 valid=ok[:,:,0];both=ok[:,:,2]
 Jm=C[:,:,4].copy()
 for a,i in zip(*np.where(~both&np.isfinite(m).all(2))):Jm[a,i]=triple(m[a,i][None,:],False)[0][0]
 Jm[~np.isfinite(m).all(2)]=np.nan
 S,v,A=np.moveaxis(V,2,0)
 fields=np.stack([C[:,:,1],S[:,:,0],S[:,:,0]+v[:,:,0],S[:,:,1],S[:,:,2],v[:,:,1],v[:,:,2],C[:,:,5],A[:,:,0],A[:,:,1],A[:,:,2],Jm,C[:,:,0],C[:,:,2],C[:,:,3],v[:,:,0]],2)
 fields[:,:,:7][~valid]=np.nan;fields[:,:,7:11][~both]=np.nan;fields[:,:,12:][~valid]=np.nan
 return np.concatenate([date,p,m,bits,personal[:,:,None],change[:,:,None],fields],axis=2)
def prefix(ax,days,xp,h,now):
 c=now[0];sub=[(d[d<c],y[d<c]) for d,y in ax]
 return windows(sub,days[days<c],xp[days<c],h,now)
def build(br,y,first=True):
 ax,days,F=source(y,br)
 r=[];g=[];sigs=[];extra=[];mat=[]
 for j,h in enumerate(H):
  data=windows(ax,days,F[:,:,j],h,days)
  ok,V,C=compute(data)
  if first:
   indices=[]
   for b in periods(y):
    start=np.datetime64(b.start_time,'D');end=np.datetime64(b.end_time,'D')
    indices.extend(np.flatnonzero((days>=start)&(days<=end))[[0,-1]])
   for d in indices:
    u=prefix(ax,days,F[:,:,j],h,days[[d]])
    for a,b in zip(u,data):np.testing.assert_equal(a,b[[d]])
    for a,b in zip(compute(u),(ok,V,C)):check(a,b[[d]])
   rows,steps=coverage(br,ax,days,y,h,data,ok,V);r.extend(rows);g.extend(steps)
   eligible=ok[:,:,2]
   diff=eligible&(data[5]!=data[6])
   extra.append(dict(branch=br,h=h,among=int((eligible&data[5]).sum()),personal=int((eligible&data[6]).sum()),difference=int(diff.sum())))
  mat.append(matrix(data,ok,V,C))
 out=np.stack(mat,axis=2).astype('<f8',order='C')
 assert out.shape==(len(days),17,3,106)
 return out,r,g,extra
def run():
 frozen('SYNTH724b.txt')
 assert '\nOK\n' in (D/'TEST724_3.txt').read_text()
 r=[];g=[];stamps=[];extra=[]
 combined=hashlib.sha256()
 for br,y in [('full',2016),('T2019',2018)]:
  F,rows,gates,aux=build(br,y)
  raw=F.tobytes()
  combined.update(raw)
  stamps.append(dict(branch=br,length=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
  r.extend(rows);g.extend(gates);extra.extend(aux)
  print(stamps[-1],flush=True)
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(D/'source636.csv'),check_exact=True)
 ds=gate(g)
 print(pd.DataFrame(ds).to_string(index=False))
 print(pd.DataFrame(extra))
 print('stream',combined.hexdigest())
 for name,a in [('summary',r),('steps',g),('gate',ds),('async',extra),('stream',stamps)]:
  pd.DataFrame(a).to_csv(D/(name+'724.csv'),index=False,mode='x')
 print('PASS')
if __name__=='__main__':run()
