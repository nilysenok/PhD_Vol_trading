from run592 import D,P,repo,read,sha,INPUT
from core618 import *
import pandas as pd
import subprocess
card='docs/plany/gibrid/kartochki/K621_krug618.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','a01eef343:'+card],cwd=D)
def write(tag,entries):
 pd.DataFrame(entries).to_csv(D/(tag+'618.csv'),mode='x',index=False)
def blocks(y):
 return [*pd.period_range('2014Q4',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]
def precheck(save=False):
 assert 'Ran 16 tests' in (D/'TEST618_0.txt').read_text() and '\nOK\n' in (D/'TEST618_0.txt').read_text()
 entries=[]
 for br,y in [('full',2016),('T2019',2018)]:
  raw=read(y)
  data=axis(raw.loc[raw.date.dt.year<y])
  assert all((y0[d0<np.datetime64("2014-10-01")]>0).sum()>=22 for d0,y0 in data)
  for h in H:
   n=k=m=t=0;ok=[];outer=[];first=[None]*17
   for b in blocks(y)[:-1]:
    days=np.unique(raw.loc[raw.date.between(b.start_time,b.end_time),'date'].to_numpy(dtype='datetime64[D]'))
    d,r,z,count=support(data,days,h)
    if str(b)!='2014Q4':
     ok.append(min(n,m)>=22 and count>0)
     ready=calendar(data,days)[0]
     available=[];recent=[]
     for i,(ds,yy) in enumerate(data):
      ids=np.flatnonzero((ds>=days[0])&(ds<=days[-1]))
      req=ids[ready[days.searchsorted(ds[ids])]]
      req=req[req+h<len(ds)]
      j=req[yy[req+h]>=0]
      if len(j) and first[i] is None:first[i]=ds[j[0]+h]
      tag=j[(yy[j+h]>0)&(ds[j+h]<=days[-1])]
      available.append(sum(ds[tag]>first[i]) if first[i] is not None else 0)
      recent.append(sum(ds[tag]>ds[j[0]+h]) if len(j) else 0)
     outer.append(ok[-1] and min(available)>0)
     entries.append(dict(history=t,minimum=min(available),names=sum(a>0 for a in available),local=sum(a>0 for a in recent),second=outer[-1],branch=br,block=str(b),h=h,dates=n,rows=k,pairs=m,transitions=z,ready=count,active=ok[-1]))
     t+=count
    n+=d;k+=r;m+=z
   print('support',br,h,sum(ok),sum(outer),len(ok),flush=True)
   gate(ok);gate(outer)
 tab=pd.DataFrame(entries).to_csv(index=False)
 if save:write('support',entries)
 assert (D/'support618.csv').read_text()==tab
 INPUT.clear()
from copy import deepcopy
features618=features
def generate(save=False,features=False,pairs=False):
 precheck()
 old=pd.read_csv(D/'freeze616.csv',dtype={'block':str}).set_index(['branch','block','h','rule']).sha256.to_dict()
 oldf=pd.read_csv(D/'features614.csv',dtype={'block':str}).set_index(['branch','block','h']).sha256.to_dict()
 oldp=pd.read_csv(D/'pairs614.csv',dtype={'block':str}).set_index(['branch','block','h']).sha256.to_dict()
 diag=[];hist=[];duplicate={};pair_list=[];windows=[];counts=[];params=[];frozen=[];feat=[]
 for branch,year in [('full',2016),('T2019',2018)]:
  memory={h:Filter(h) for h in H};raw=read(year);prior={h:[] for h in H};extra={h:[] for h in H}
  for period in blocks(year):
   c=np.datetime64(period.start_time,'D');end=np.datetime64(period.end_time,'D')
   meta=dict(branch=branch,block=str(period))
   frame=raw[raw.date<=pd.Timestamp(end)]
   block=frame[frame.date>=pd.Timestamp(c)]
   dates=np.unique(block.date.to_numpy(dtype='datetime64[D]'))
   axes=axis(frame);pack=signals(axes,c,dates)
   _,xp,B,t=pack
   inside=period.freqstr.startswith("Q")
   Xs,intervals,Q,at=features618(axes,dates,pack,inside)
   if save:
    print('block',meta,flush=True)
    for j in (0,-1):
     prefix=axis(frame[frame.date<pd.Timestamp(dates[j])].copy())
     dt=dates[dates<=dates[j]]
     part=signals(prefix,c,dt)
     for x,y in zip(pack,part):np.testing.assert_array_equal(x[j],y[-1])
     px,pw,*_=features618(prefix,dt,part)
     np.testing.assert_array_equal(px[-1],Xs[j]);assert pw[-1]==intervals[j]
   F={}
   for m,h in enumerate(H):
    X=Xs[:,:,:,m]
    tag=dict(**meta,h=h);digest=sha(X)
    assert duplicate.setdefault((str(period),h,'features'),digest)==digest
    assert digest==oldf[branch,str(period),h]

    if save:
     for s,u in zip(dates,intervals):windows.append(dict(**tag,s=str(s),u=u))

    if inside:
     q=Q[:,:,:,m];pdigest=sha(q)
     assert pdigest==oldp[branch,str(period),h]
     pair_list.append(dict(**tag,days=len(q),sha256=pdigest))
     assert duplicate.setdefault((str(period),h,'pair'),pdigest)==pdigest
     if pairs:yield q
    if period!=blocks(year)[0]:
     beta=direct(prior[h],extra[h],c,tag,params)
     Xp=xp[:,:,m];T=Xp*np.exp(np.einsum('tni,i->tn',X[:,:,1:],beta))
     for code,mat in zip(['B','XP','T'],[B,Xp,T]):assert sha(mat)==old[branch,str(period),h,code]
     if save:origin=deepcopy(memory[h])
     F[h],w,ends=memory[h].issue(axes,dates,B,Xp,T)
     feat.append(dict(**tag,days=len(X),sha256=sha(w)))
     assert duplicate.setdefault((str(period),h,'weights'),sha(w))==sha(w)
     if features:yield w
     if save:
      for r in (1,len(dates)):
       trimmed=axis(frame[frame.date<pd.Timestamp(dates[r-1])].copy())
       a,b,_=deepcopy(origin).issue(trimmed,dates[:r],B[:r],Xp[:r],T[:r])
       np.testing.assert_array_equal(a,F[h][:r]);np.testing.assert_array_equal(b,w[:r])
      for i,nm in enumerate(NAMES):
       hist.append(dict(**tag,ticker=nm,n0=ends[0][0][i],n1=ends[1][0][i],v0=str(ends[0][1][i]),v1=str(ends[1][1][i])))
       for j,key in enumerate(RULES[4:]):
        p=w[:,i,j]
        diag.append(dict(**tag,ticker=nm,rule=key,lo=min(p),mean=p.mean(),hi=max(p),change=np.mean(p[1:]!=p[:-1]),change12=np.mean(abs(np.diff(p))>1.e-12)))
     for j,rule in enumerate(RULES):
      f=F[h][:,:,j];digest=sha(f)
      assert duplicate.setdefault((str(period),h,rule),digest)==digest
      frozen.append(dict(**tag,rule=rule,days=len(dates),sha256=digest))
     if save:pd.DataFrame(frozen[-42:]).to_csv(D/'freeze618.csv',index=False,header=len(frozen)==42,mode='x' if len(frozen)==42 else 'a') if h==H[-1] else None
    if period.freqstr.startswith('Q'):
     extra[h].append((q,at,X[dates.searchsorted(at),:,1:]))
     prior[h].extend(archive(axes,dates,h,X,xp[:,:,m]))
   if F:
    if not (features or pairs):yield meta,dates,block,axes,(*pack,t),F
 assert len(frozen)==756 and len(feat)==54 and len(pair_list)==54
 if save:
  for tag,val in [('history',hist),('weights',diag),('pairs',pair_list),('features',feat),('windows',windows),('params',params),('source',INPUT)]:write(tag,val);print(tag,len(val))
  print('PASS 756 SHA and 40 physically truncated S01 prefixes')
if __name__=='__main__':list(generate(True))
