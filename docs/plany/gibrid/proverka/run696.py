from pre696 import *
import core618 as old
from run592 import sha
from core687 import outcomes
def restore():
 check()
 assert (D/'AUDIT696_0.txt').read_text().count('c4a4173ac0e02088b3fb27a168bb95e9759a82114062773e2809037f1a22c8e8')==2
 assert subprocess.run(['shasum','-a','256','-c','PREFREEZE696.txt'],cwd=D).returncode==0
 betas=frame('params').set_index(['branch','block','h'],verify_integrity=True)
 saved=frame('freeze').set_index(['branch','block','h','rule'],verify_integrity=True)
 found=[];history=[];first=None
 for branch,end in [('full',2016),('T2019',2018)]:
  raw=read(end)
  for year in range(2015,end+1):
   sub=raw[raw.date.dt.year<=year].copy()
   info,s,k,v=panel(axes(sub),year)
   xp=[];t=[]
   for p in parts(year,end):
    edge=np.datetime64(p.start_time,'D')
    part=sub[sub.date<=p.end_time]
    days=np.unique(part[part.date>=p.start_time].date.to_numpy(dtype='datetime64[D]'))
    ax=old.axis(part)
    pack=old.signals(ax,edge,days)
    X=old.features(ax,days,pack,False)[0]
    for j in (0,-1):
     prefix=old.axis(part[part.date<pd.Timestamp(days[j])].copy())
     dt=days[days<=days[j]]
     cut=old.signals(prefix,edge,dt)
     np.testing.assert_equal(pack[1][j],cut[1][-1])
     np.testing.assert_equal(X[j],old.features(prefix,dt,cut,False)[0][-1])
    U=pack[1];T=np.zeros_like(U)
    for m,h in enumerate(H):
     key=branch,str(p),h
     b=betas.loc[key,[f'b{j}' for j in range(6)]].to_numpy(dtype=float)
     T[:,:,m]=U[:,:,m]*np.exp(np.einsum('tni,i->tn',X[:,:,1:,m],b))
     for code,y in [('T',T[:,:,m]),('XP',U[:,:,m])]:
      sig=sha(y);assert sig==saved.loc[key+(code,),'sha256']
      found.append(dict(branch=branch,block=str(p),h=h,rule=code,n=len(days),sha=sig))
    xp.append(U);t.append(T)
   F,G=np.concatenate(xp),np.concatenate(t)
   assert len(F)==len(k)
   if year==2015:
    if first is None:first=F,G
    else:np.testing.assert_equal(first,(F,G))
   history.append((branch,year,old.axis(sub),v,F[k],G[k]))
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),frame('source'))
 assert pd.DataFrame(found).to_csv(index=False)==(D/'keys696.csv').read_text()
 print('PASS 108 own T XP exact SHA and 36 physical cuts before assignment',flush=True)
 return history
def main():
 history=restore()
 profiles=[];changes=[];tables=[];past={};shared={}
 for branch,year,axis,v,xp,t in history:
  c,z=state(xp,t);r=outcomes(axis,v,xp)
  for j,h in enumerate(H):
   rows=annual([profile(r[:,i,j],z[:,i,j],c[:,i],v[:,i,j]) for i in range(17)])
   key=dict(branch=branch,year=year,h=h)
   for i,(a,_) in enumerate(rows[0]):
    profiles.append(dict(**key,ticker=NAMES[i],**a))
    if year==2015:assert shared.setdefault((i,h),a)==a
   if year>2015:
    data,summary=compare(past[h],rows)
    tables.append(dict(**key,**summary))
    for i,g in enumerate(data):changes.append(dict(**key,ticker=NAMES[i],**g))
   past[h]=rows
 assert (len(profiles),len(changes),len(tables))==(306,204,12)
 for name,seq in [('profiles',profiles),('changes',changes),('summary',tables)]:write(name,seq)
 print(pd.DataFrame(tables).to_string(index=False))
 print('PASS')
if __name__=='__main__':main()
