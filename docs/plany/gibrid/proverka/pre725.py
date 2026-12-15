from core725 import *
from run724 import load,frozen,periods,D,P,repo,read,INPUT,subprocess,pd
card='docs/plany/gibrid/kartochki/K728_krug725.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','b5b40c90c:'+card],cwd=D)
def write(tag,entries):pd.DataFrame(entries).to_csv(D/(tag+'725.csv'),index=False,mode='x')
def support(br,b,cal,now):
 ready,idx,_,mask=layout(cal,now)
 for j in (0,-1):
  clipped=[d[d<now[j]] for d in cal]
  r,u,_,m=layout(clipped,now[[j]])
  np.testing.assert_equal(r,ready[[j]])
  np.testing.assert_equal(u,idx[[j]])
  for i in np.flatnonzero(r[0]):np.testing.assert_equal(m[i][u[0,i]],mask[i][idx[j,i]])
 rows=[];pu=set();pv=set()
 for i,ds in enumerate(cal):
  times=now[ready[:,i]]
  a=[];c=[]
  for u in idx[ready[:,i],i]:
   origins=np.unique(ds[u]);targets=np.unique(ds[np.r_[u+1,u+5,u[:17]+22]])
   a.append(len(origins));c.append(len(targets))
   pu.update(origins);pv.update(targets)
  rows.append(dict(branch=br,block=b,ticker=NAMES[i],requests=len(now),ready=len(times),first=str(times[0]) if len(times) else '',last=str(times[-1]) if len(times) else '',origins=min(a,default=0),targets=min(c,default=0)))
 return rows,int(len(pu)>=22 and len(pv)>=22 and all(z['ready'] and z['origins']==34 and z['targets']>=22 for z in rows))
def prepare():
 frozen('SYNTH725.txt')
 assert '\nOK\n' in (D/'TEST725_1.txt').read_text()
 old=load(D/'freeze618.csv')
 rows=[];gates=[]
 for br,y in [('full',2016),('T2019',2018)]:
  df=read(y)[['date','ticker']]
  df=df[df.date.dt.year>=2015]
  cal=[df.loc[df.ticker==i,'date'].to_numpy(dtype='datetime64[D]') for i in NAMES]
  days=np.unique(np.concatenate(cal))
  states=[]
  for p in periods(y):
   now=days[(days>=np.datetime64(p.start_time,'D'))&(days<=np.datetime64(p.end_time,'D'))]
   info=old[(old.branch==br)&(old.block==str(p))&(old.rule=='XP')]
   assert len(info)==3 and set(info.h)==set(H) and (info.days==len(now)).all()
   data,state=support(br,str(p),cal,now)
   rows+=data;states.append(state)
  n=len(states)-1;w=sum(states[:-1])
  gates.append(dict(branch=br,n=n,wins=w,outer=states[-1],passed=int(w*4>=n*3 and states[-1])))
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(D/'source636.csv'),check_exact=True)
 print(pd.DataFrame(rows).groupby(['branch','block']).agg(dict(ready=['min','max'],origins=['min','max'],targets=['min','max'])))
 print(gates)
 write('support',rows);write('gate',gates)
 print('PASS' if min(t['passed'] for t in gates) else 'STOP')
if __name__=='__main__':prepare()
