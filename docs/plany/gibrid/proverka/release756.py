from pre756 import *
fields='x a18 a23 a28 d18 d28 m23 m18 m28'.split()
eps=Q('1e-12')
def stat(ctx,channel,group,axis,key,rel=False):
 w=len(group);r=sum(map(len,group))
 tag=dict(**ctx,signal=signals[channel],axis=axis,key=key,n=r,dates=w)
 if not w:return dict(**tag,positive=0,stable=0,**dict.fromkeys(fields))
 daily=[]
 for day in group:
  a=[Q(0)]*4
  for i,x,y,z in day:
   m=x[channel];a[0]+=m
   for j,k in enumerate(z if rel else y):a[j+1]+=m*k
  daily.append([t/(w*len(day)) for t in a])
 avg=[sum(t) for t in zip(*daily)]
 d,e=avg[2]-avg[1],avg[2]-avg[3]
 low=[avg[2]-max(row[2] for row in daily),d-max(row[2]-row[1] for row in daily),e-max(row[2]-row[3] for row in daily)]
 pos=min(avg[2],d,e)>eps
 vals=[*avg,d,e,*low]
 return dict(**tag,positive=int(pos),stable=int(pos and min(low)>eps),**dict(zip(fields,[float(t) if abs(t)>Q('1e-35') else 0. for t in vals])))
def prepare(z,u):
 days={}
 for t in np.flatnonzero(u[:,:,3].any(1)):
  x=transform(z[t])
  obs={i:[Q(int(k))/int(z[t,i,0]) for k in u[t,i,:3]] for i in np.flatnonzero(u[t,:,3])}
  mu=[sum(a)/len(obs) for a in zip(*obs.values())]
  days[t]=[(i,x[i],row,[v-m for v,m in zip(row,mu)]) for i,row in obs.items()]
  if len(obs)==17:
   for j in range(3):
    assert abs(sum((q[0]+16*q[2])*a[j] for _,q,_,a in days[t]))<Q('1e-35')
 return days
def solve():
 seal('PREFREEZE756.txt')
 assert (D/'AUDIT756_0.txt').read_text().endswith('PASS\n') and load(D/'gate756.csv').passed.all()
 r=[];results={};source=load(D/'support756.csv')
 for ctx,s,z,u,supp in stream():
  pd.testing.assert_frame_equal(pd.DataFrame(supp),source[(source.branch==ctx['branch'])&(source.block==ctx['block'])].reset_index(drop=True),check_exact=True)
  days=prepare(z,u)
  for j,sg in enumerate(signals):
   a=stat(ctx,j,list(days.values()),'all','raw')
   b=stat(ctx,j,list(days.values()),'all','relative',True)
   r.extend((a,b))
   if ctx['block']=='2014':continue
   ok=a['stable']*supp[j]['ready']
   key=ctx['branch'],sg
   wins=results.setdefault(key,[])
   if 'Q' in ctx['block']:wins.append(ok);continue
   names=0
   for i,nm in enumerate(NAMES):
    sub=[[item] for day in days.values() for item in day if item[0]==i]
    row=stat(ctx,j,sub,'ticker',nm)
    names+=row['positive'];r.append(row)
   for month in pd.period_range(ctx['block']+'-01',ctx['block']+'-12',freq='M'):
    sub=[day for t,day in days.items() if s[t].astype('datetime64[M]')==np.datetime64(str(month),'M')]
    r.append(stat(ctx,j,sub,'month',str(month)))
   results[key]=dict(branch=key[0],signal=sg,names=names,wins=sum(wins),outer=ok,passed=int(ok and names>=9 and 4*sum(wins)>=3*len(wins)))
 output('moments',r)
 output('decision',list(results.values()))
 print('PASS')
if __name__=='__main__':solve()
