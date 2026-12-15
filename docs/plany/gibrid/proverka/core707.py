from core687 import NAMES,H,labels,np,BAD
from math import log,fsum
import hashlib
def maskgrid(ds,t,o,c):
 needed=ds[:,None]+(600+10*np.arange(51))*np.timedelta64(1,'m')
 j=np.searchsorted(t,needed)
 hit=j<len(t)
 hit[hit]=t[j[hit]]==needed[hit]
 hit[hit]=(o[j[hit]]>0)&(c[j[hit]]>0)
 hit[ds==BAD]=False
 return hit
def eligible(rv):
 good=np.zeros(len(rv),bool)
 for k in range(22,len(rv)):
  window=rv[k-22:k]
  good[k]=np.isfinite(window).all() and (window>=0).all() and fsum(window)/22>0
 return good
def statuses(ds,grid,rv,days):
 assert len(ds)==len(grid)==len(rv)
 t=ds.searchsorted(days)
 output=np.zeros((len(t),2,4),np.uint8)
 for l,n in enumerate((44,66)):
  output[:,l,0]=t>=n+22
  for p,sig in enumerate([grid.all(1),eligible(rv)],1):
   missing=np.r_[0,np.cumsum(~sig)]
   output[:,l,p]=(t>=n)&(missing[t]==missing[(t-n).clip(0)])
  output[:,l,3]=output[:,l,:3].all(1)
 return output
def distribution(v):
 a=v.sum(0)
 return (a/a.sum()+1/51)/2 if a.sum() else np.ones(51)/51
def day(x,u,b):
 assert x.shape==(44,51) and b>0
 earlier=x[:22];recent=x[22:]
 p=distribution(recent)
 w=1/(51*p);old=1/(51*distribution(earlier))
 def contrast(w):
  return log((b+fsum(u*w))/(b+fsum(u)*fsum(w)/51))
 def inner(w):
  center=u[0]*w[0]+u[-1]*w[-1]+fsum(w[1:-1])*fsum(u[1:-1])/49
  return log((b+fsum(u*w))/(b+center))
 turn=w.copy();turn[1:-1]=np.roll(w[1:-1],17)
 S=contrast(w);S17=contrast(np.roll(w,17));SO=contrast(old)
 K=log((b+fsum(w)*fsum(u)/51)/(b+fsum(u)))
 V=inner(w);V17=inner(turn)
 H0=max(fsum(abs(p-distribution(np.delete(recent,j,axis=0))))/2 for j in range(22))
 W=recent.sum(1).max()/recent.sum() if recent.sum()>0 else 0.
 assert H0<=.5*W+1e-12
 assert abs(S+K-log((b+fsum(u*w))/(b+fsum(u))))<1e-12
 return np.array([S,S17,SO,K,V,V17,H0,W,H0*S,W*S,H0*S17])
def measure(x,b,k):
 mat=np.array([day(x[j-44:j]/b[j-44:j,None],x[j],b[j]) for j in range(k-22,k)])
 z=mat.mean(0)
 return np.r_[z,z[0]*z[6]]
def annual(key,name,days,personal,grid,status):
 full=grid.all(1);m=r=0
 for ok in full:
  r=r+1 if ok else 0
  m=max(m,r)
 cols={f'{v}_{w}':int(status[:,j,k].sum()) for j,v in enumerate('SL') for k,w in enumerate(['len','price','B','ok'])}
 return dict(**key,ticker=name,requests=len(days),**cols,sha256=hashlib.sha256(status.tobytes()).hexdigest(),
  days=len(personal),complete=int(full.sum()),run=m,**{f'miss{j}':int(k) for j,k in enumerate((~grid).sum(0))})
def blocks(meta,ds,personal,flags,cut,end):
 v=labels(ds,personal,cut)
 current=(ds>=cut)&(ds<end)
 result=[]
 for m,h in enumerate(H):
  for j,mode in enumerate('SL'):
   fit=flags[:len(v),:,j,3].astype(bool)&~np.isnat(v[:,:,m])
   pool=len(np.unique(v[:,:,m][fit]))
   for i,name in enumerate(NAMES):
    dates=v[:,i,m][fit[:,i]];count=int(flags[current,i,j,3].sum())
    assert (dates<cut).all() and (dates>ds[:len(v)][fit[:,i]]).all()
    result.append(dict(**meta,h=h,ticker=name,mode=mode,pairs=len(dates),dates=len(np.unique(dates)),pooled=pool,usable=count,active=int(len(dates)>0 and count>0 and pool>=22)))
 return result
def gate(rows):
 out=[]
 for br,n in [('full',4),('T2019',12)]:
  for h in H:
   for mode in 'SL':
    state={}
    for r in rows:
     if (r['branch'],r['h'],r['mode'])==(br,h,mode):
      state.setdefault(r['block'],[]).append(r['active'])
    assert len(state)==n+1 and all(len(x)==17 for x in state.values())
    wins=sum(all(v) for key,v in state.items() if 'Q' in key)
    outer=sum(all(v) for key,v in state.items() if 'Q' not in key)
    out.append(dict(branch=br,h=h,mode=mode,n=n,wins=wins,outer=outer,passed=int(wins*4>=n*3 and outer)))
 return out
