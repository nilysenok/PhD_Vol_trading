from run592 import D,P,repo,read,sha,INPUT
from core671 import *
import pandas as pd
import subprocess,hashlib
card='docs/plany/gibrid/kartochki/K674_krug671.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','0268c0b57:'+card],cwd=D)
def write(tag,entries):
 pd.DataFrame(entries).to_csv(D/(tag+'671.csv'),mode='x',index=False)
def blocks(y):
 return [*pd.period_range('2014Q4',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]

def precheck(save=False):
 assert 'Ran 7 tests' in (D/'TEST671_1.txt').read_text() and '\nOK\n' in (D/'TEST671_1.txt').read_text()
 import run618
 run618.precheck()
 old=pd.read_csv(D/'support618.csv').set_index(['branch','block','h'])
 entries=[];history=[];failure=[];personal=[];prior={};maps=[];signatures=[]
 for br,y in [('full',2016),('T2019',2018)]:
  raw=read(y);dates=np.unique(raw.date.to_numpy(dtype="datetime64[D]"))
  data=axis(raw.loc[raw.date.dt.year<y])
  mem={h:[] for h in H}
  path=observations(raw,np.datetime64(f'{y+1}-01-01'))
  for period in blocks(y)[1:]:
   blk=str(period)
   days=dates[(dates>=period.start_time.to_datetime64())&(dates<=period.end_time.to_datetime64())]
   key0=dict(branch=br,block=blk)
   pars=estimate_all(path,days[0])
   complete=min(p.count.min() for p in pars)>0
   xx=issue(path,days,pars)
   for i,p in enumerate(pars):
    rec=dict(**key0,ticker=NAMES[i],n=p.count.sum(),**dict(zip(['n00','n01','n10','n11'],p.count.ravel())))
    if complete:
     rec.update(W=p.W,kappa=p.kappa,l=p.l,l0=p.L[0],l1=p.L[1],rho=p.rho,r0=p.r[0],r1=p.r[1],**dict(zip(['P00','P01','P10','P11'],p.P.ravel())),boundary=int(p.rho in (0,1)),bound0=int(p.r[0] in (0,1)),bound1=int(p.r[1] in (0,1)))
    maps.append(rec)
   for k in (0,-1):
    sub=raw[raw.date<pd.Timestamp(days[k])]
    a0=observations(sub,days[k]);p0=estimate_all(a0,days[0])
    for p,q in zip(pars,p0):
     for t in vars(p):np.testing.assert_equal(getattr(p,t),getattr(q,t))
    short=issue(a0,days[:1] if k==0 else days,p0)
    for h in H:np.testing.assert_array_equal(short[h][-1],xx[h][k])
   for h in H:signatures.append(dict(**key0,h=h,sha256=sha(xx[h])))
   by_state=np.min([p.count.flatten() for p in pars],axis=0)
   print('minimum',br,blk,by_state,flush=True)
   if not complete:failure.append((br,blk,'minimum'))
   if 'Q' not in blk:continue
   for h in H:
    X=xx[h]
    assert prior.setdefault((blk,h),sha(X))==sha(X)
    history.append(dict(branch=br,block=blk,h=h,n=X[:,:,18].sum()))
    extra=[]
    for j,t in enumerate('SVA'):
     key=dict(branch=br,block=blk,h=h,signal=t,row_min=min(by_state))
     current=[len(a[0]) for a in pairs_for(data,days,X,j,h,positive=True)]
     extra.append(pairs_for(data,days,X,j,h))
     ok=complete and old.loc[(br,blk,h),'second'] and min(current)>0
     for k,mode in enumerate('RLEGUC'):
      n,ctr,spread,ds,ids,x,r,w,v=prepare(mem[h],j,k)
      count=n*(spread>1.e-12)
      assert (v<days[0]).all()
      key['days'+mode]=len(ds);key['min'+mode]=int(min(count))
      for i,name in enumerate(NAMES):
       personal.append(dict(branch=br,block=blk,h=h,signal=t,rule=mode,ticker=name,n=n[i],active=count[i],current=current[i]))
      ok=ok and len(ds)>=22 and min(count)>0
      if k:
       distance=max((np.max(abs(a[:,0]-a[:,k])) for b in mem[h] for s,v,a,r in b[j] if len(a)),default=0.)
       key['distance'+mode]=distance;diff=distance>1.e-12
       key['diff'+mode]=diff
       rho=cosine(mem[h],j,k);key["cosine"+mode]=rho
       ok=ok and diff and rho<1.-1.e-12
     entries.append(dict(**key,current=min(current),active=bool(ok)))
    mem[h].append(extra)
 tab=pd.DataFrame(entries)
 if save:write('maps',maps);write('keys',signatures)
 if save:
  write('support',entries);write('personal',personal);write('input',INPUT);write('coverage',history)
 assert (D/'support671.csv').read_text()==tab.to_csv(index=False)
 INPUT.clear()
 for key,g in tab.groupby(['branch','h','signal']):
  print('new',key,g.active.sum(),len(g),flush=True)
  try:gate(g.active.tolist())
  except ValueError:failure.append(key)
 print('failures',failure)
 if failure:raise ValueError('unsupported')

if __name__=="__main__":precheck(True)
