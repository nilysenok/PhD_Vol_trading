from run592 import D,P,repo,read,sha,INPUT
from core676 import *
import pandas as pd
import subprocess,hashlib
card='docs/plany/gibrid/kartochki/K679_krug676.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','97ee6a3fd:'+card],cwd=D)
def write(tag,entries):
 pd.DataFrame(entries).to_csv(D/(tag+'676.csv'),mode='x',index=False)
def blocks(y):
 return [*pd.period_range('2014Q4',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]

def precheck(save=False):
 assert 'Ran 8 tests' in (D/'TEST676_0.txt').read_text() and '\nOK\n' in (D/'TEST676_0.txt').read_text()
 import run618
 run618.precheck()
 oldp=pd.read_csv(D/'params592.csv',dtype={'block':str},float_precision='round_trip')
 keys=pd.read_csv(D/'freeze618.csv',dtype={'block':str}).set_index(['branch','block','h','rule'])
 opened=pd.read_csv(D/'opened672.csv',dtype={'block':str})
 oldmask=pd.read_csv(D/'graph674.csv',usecols=['branch','block','s','ticker','ready'],dtype={'block':str})
 prices=[]
 old=pd.read_csv(D/'support618.csv').set_index(['branch','block','h'])
 entries=[];history=[];failure=[];personal=[];prior={};maps=[];signatures=[]
 for br,y in [('full',2016),('T2019',2018)]:
  raw=read(y);dates=np.unique(raw.date.to_numpy(dtype="datetime64[D]"))
  data=axis(raw.loc[raw.date.dt.year<y])
  mem={h:[] for h in H}
  path=series(raw,np.datetime64(f'{y+1}-01-01'))
  for period in blocks(y)[1:]:
   blk=str(period)
   days=dates[(dates>=period.start_time.to_datetime64())&(dates<=period.end_time.to_datetime64())]
   assert np.array_equal(days.astype(str),opened[(opened.branch==br)&(opened.block==blk)].s)
   p=oldp[(oldp.branch==br)&(oldp.block==blk)]
   xp,_=xp_fixed(axis(raw[raw.date<pd.Timestamp(days[-1])]),days,p)
   verifyprice(xp,days,(br,blk),keys)
   short=[]
   for n in (1,len(days)):
    sub=raw[raw.date<pd.Timestamp(days[n-1])]
    op=series(sub,days[n-1])
    pr,_=xp_fixed(axis(sub),days[:n],p)
    np.testing.assert_equal(pr,xp[:n])
    short.append((n,op))
   for l,h in enumerate(H):
    pp,pars,X,val=cohort(path,days,h,xp[:,:,l])
    complete=all(q.ok for q in pars)
    key0=dict(branch=br,block=blk,h=h)
    prices.append(dict(**key0,days=len(days),sha256=sha(xp[:,:,l])))
    if l==0:
     mask=oldmask[(oldmask.branch==br)&(oldmask.block==blk)]
     np.testing.assert_equal(mask.ticker.to_numpy(),np.tile(NAMES,len(days)))
     np.testing.assert_equal(mask.s.to_numpy(),np.repeat(days.astype(str),17))
     np.testing.assert_equal(mask.ready.to_numpy(),X[:,:,18].ravel())
     for i,q in enumerate(pars):
      rec=dict(branch=br,block=blk,ticker=NAMES[i],**dict(zip(['n00','n01','n10','n11'],q.count)),**{k:getattr(q,k) for k in ['ready','minimum','maximum','negative','positive','error','cauchy']})
      maps.append(rec)
    for n,op in short:
     ps,qs,Y,part=cohort(op,days[:n],h,xp[:n,:,l])
     for p0,p1 in zip(pp,ps):
      for a,b in zip(p0,p1):np.testing.assert_equal(a,b)
     np.testing.assert_array_equal(X[:n],Y);np.testing.assert_array_equal(val[:n],part)
    signatures.append(dict(**key0,sha256=sha(X)))
    by_state=np.min([p.count.flatten() for p in pars],axis=0)
    print('minimum',br,blk,h,by_state,flush=True)
    if not complete:failure.append((br,blk,h,'minimum'))
    if 'Q' not in blk:continue
    assert prior.setdefault((blk,h),sha(X))==sha(X)
    history.append(dict(branch=br,block=blk,h=h,n=X[:,:,18].sum()))
    extra=[]
    for j,t in enumerate('SVA'):
     key=dict(branch=br,block=blk,h=h,signal=t,row_min=min(by_state))
     for ix,mode in enumerate('RLEGUC'):
      if mode in 'RUC':key['peak'+mode]=abs(X[:,:,6*j+ix]).max()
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
 t=pd.DataFrame(maps)
 oldlaw=pd.read_csv(D/'maps675.csv',dtype={'block':str})
 cols0=['branch','block','ticker','n00','n01','n10','n11','ready','minimum','maximum']
 pd.testing.assert_frame_equal(t[cols0],oldlaw[cols0],check_exact=True)
 tab=pd.DataFrame(entries)
 if save:write('prices',prices);write('maps',maps);write('keys',signatures)
 if save:
  write('support',entries);write('personal',personal);write('input',INPUT);write('coverage',history)
 assert (D/'support676.csv').read_text()==tab.to_csv(index=False)
 INPUT.clear()
 for key,g in tab.groupby(['branch','h','signal']):
  print('new',key,g.active.sum(),len(g),flush=True)
  try:gate(g.active.tolist())
  except ValueError:failure.append(key)
 print('failures',failure)
 if failure:raise ValueError('unsupported')

if __name__=="__main__":precheck(True)
