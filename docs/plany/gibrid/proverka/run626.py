from run592 import D,P,repo,read,sha,INPUT
from core626 import *
import pandas as pd
import subprocess,hashlib
card='docs/plany/gibrid/kartochki/K629_krug626.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','10fa4c46c:'+card],cwd=D)
def write(tag,entries):
 pd.DataFrame(entries).to_csv(D/(tag+'626.csv'),mode='x',index=False)
def blocks(y):
 return [*pd.period_range('2014Q4',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]
from run624 import read
def precheck(save=False):
 assert 'Ran 24 tests' in (D/'TEST626_1.txt').read_text() and '\nOK\n' in (D/'TEST626_1.txt').read_text()
 entries=[]
 for br,y in [('full',2016),('T2019',2018)]:

  raw=read(y);grid=states(raw[raw.date.dt.year<y])
  data=axis(raw.loc[raw.date.dt.year<y])
  assert all((y0[d0<np.datetime64("2014-10-01")]>0).sum()>=22 for d0,y0 in data)
  for h in H:
   n=k=m=t=0;ok=[];outer=[];first=[None]*17;past=0;feedback=[]
   for b in blocks(y)[:-1]:
    days=np.unique(raw.loc[raw.date.between(b.start_time,b.end_time),'date'].to_numpy(dtype='datetime64[D]'))
    d,r,z,count=support(data,days,h)
    if str(b)!='2014Q4':
     ok.append(min(n,m)>=22 and count>0)
     ready=calendar(data,days)[0]
     net=graph(grid,days[0],h);valid=features(grid,days,net)[0][:,0,0]>0
     available=[];recent=[];starts=set();pos=[]
     for i,(ds,yy) in enumerate(data):
      ids=np.flatnonzero((ds>=days[0])&(ds<=days[-1]))
      use=valid[days.searchsorted(ds[ids[:-h]])]
      starts.update(ds[ids[:-h][(yy[ids[h:]]>=0)&use]])
      pos.append(int(sum((yy[ids[h:]]>0)&use)))
      req=ids[ready[days.searchsorted(ds[ids])]]
      req=req[req+h<len(ds)]
      j=req[yy[req+h]>=0]
      if len(j) and first[i] is None:first[i]=ds[j[0]+h]
      tag=j[(yy[j+h]>0)&(ds[j+h]<=days[-1])]
      available.append(sum(ds[tag]>first[i]) if first[i] is not None else 0)
      recent.append(sum(ds[tag]>ds[j[0]+h]) if len(j) else 0)
     outer.append(ok[-1] and min(available)>0)
     feedback.append(outer[-1] and net[1]>=22 and past>=22 and min(pos)>0)
     entries.append(dict(npairs=net[1],prior=past,opened=min(pos),feedback=feedback[-1],history=t,minimum=min(available),names=sum(a>0 for a in available),local=sum(a>0 for a in recent),second=outer[-1],branch=br,block=str(b),h=h,dates=n,rows=k,pairs=m,transitions=z,ready=count,active=ok[-1]))
     t+=count;past+=len(starts)
    n+=d;k+=r;m+=z
   print('support',br,h,sum(ok),sum(outer),sum(feedback),len(ok),flush=True)
   gate(ok);gate(outer);gate(feedback)
 tab=pd.DataFrame(entries).to_csv(index=False)
 if save:write('support',entries)
 assert (D/'support626.csv').read_text()==tab
 INPUT.clear()
def generate(save=False,features=False,pairs=False):
 precheck()
 import run618
 capture=pd.read_csv(D/'freeze618.csv',dtype={'block':str}).set_index(['branch','block','h','rule']).sha256.to_dict()
 sup=pd.read_csv(D/'support626.csv').set_index(['branch','block','h'])
 params=[];counts=[];feat=[];opened=[];freeze=[];duplicate={};last=None;graphs=[];energy=[]
 signals=pd.read_csv(D/"features624.csv",dtype={"block":str}).set_index(["branch","block","h"]).sha256.to_dict()
 prev=pd.read_csv(D/"freeze624.csv",dtype={"block":str}).set_index(["branch","block","h","rule"]).sha256.to_dict()
 for meta,days,block,axes,pack,parent in run618.generate(False):
  br,blk=meta.values();c=days[0]
  if last!=br:
   raw=read(2016 if br=='full' else 2018)
   grid=states(raw)
   mem={h:[] for h in H};last=br
  if save:
   print('block',br,blk,flush=True)
   cuts=[(n,states(raw[raw.date<pd.Timestamp(days[n-1])].copy())) for n in (1,len(days))]
  F={}
  for h in H:
   key=dict(**meta,h=h);path=parent[h][:,:,[0,1,2,3,5]]
   for j,r in enumerate(RULES[:5]):assert sha(path[:,:,j])==capture[br,blk,h,r]
   net=graph(grid,c,h)
   beta=solve(mem[h],c,key,params)
   if 'Q' in blk:assert params[-1]['active_days']==sup.loc[(br,blk,h),'prior']
   ade,u,e=globals()['features'](grid,days,net)
   x=model(path,ade,days,key,energy if save else None)
   F[h]=predict(path,x,beta)
   feat.append(dict(**key,days=len(days),sha256=sha(x[:,:,1:])))
   assert sha(ade)==signals[br,blk,h]
   if features:yield x[:,:,1:]
   if save:
    for n,g in cuts:
     short=graph(g,c,h)
     a,uu,ee=globals()['features'](g,days[:n],short)
     assert short[1:]==net[1:]
     for q,r in [(short[0],net[0]),(uu,u[:n]),(ee,e[:n]),(a,ade[:n]),(predict(path[:n],model(path[:n],a),beta),F[h][:n])]:
      np.testing.assert_array_equal(q,r)
    for s,ut,et,active in zip(days,u,e,ade[:,0,0]):
     opened.append(dict(**key,s=str(s),u=str(ut),e=str(et),active=bool(active)))
    for label,w in zip('LJC',net[0]):
     for i,nm in enumerate(NAMES):
      for l,donor in enumerate(NAMES):
       graphs.append(dict(**key,signal=label,ticker=nm,donor=donor,weight=w[i,l],pairs=net[1],last=net[2]))
   for j,r in enumerate(RULES):
    f=F[h][:,:,j];digest=sha(f)
    if j<5:assert prev[br,blk,h,r]==digest
    assert duplicate.setdefault((blk,h,r),digest)==digest
    freeze.append(dict(**key,rule=r,days=len(days),sha256=digest))
    if save and j>=5:
     ref=path[:,:,1]
     dif=(abs(f-ref)>1.e-14+1.e-10*abs(ref)).sum(0)
     for i,name in enumerate(NAMES):counts.append(dict(**key,rule=r,ticker=name,different=dif[i]))
   if save:pd.DataFrame(freeze[-17:]).to_csv(D/'freeze626.csv',mode='x' if len(freeze)==17 else 'a',header=len(freeze)==17,index=False)
   if 'Q' in blk:mem[h].append(examples(axes,days,h,x,path[:,:,1]))
  if not features:yield meta,days,block,axes,pack,F
 assert len(freeze)==918 and len(feat)==54
 if save:
  assert pd.DataFrame(graphs).to_csv(index=False)==(D/'graph624.csv').read_text()
  assert pd.DataFrame(opened).to_csv(index=False)==(D/'opened624.csv').read_text()
  for tag,val in [('energy',energy),('features',feat),('counts',counts),('params',params),('source',INPUT)]:write(tag,val);print(tag,len(val))
  print('PASS 918 SHA, 270 reused outputs and 36 physical cuts')
if __name__=='__main__':list(generate(True))
