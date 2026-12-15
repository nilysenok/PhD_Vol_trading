from run592 import D,P,repo,read,sha,INPUT
from core635 import *
import pandas as pd
import subprocess,hashlib
card='docs/plany/gibrid/kartochki/K638_krug635.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','b03a10b9e:'+card],cwd=D)
def write(tag,entries):
 pd.DataFrame(entries).to_csv(D/(tag+'635.csv'),mode='x',index=False)
def blocks(y):
 return [*pd.period_range('2014Q4',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]

def jump_series(y):
 assert y in (2016,2018)
 path=repo.parent/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
 cond=[('date','>=',pd.Timestamp(2014,1,1)),('date','<',pd.Timestamp(y+1,1,1)),('ticker','in',list(NAMES))]
 X=pd.read_parquet(path,columns=['ticker','date','rv','jump','bv'],filters=cond).sort_values(['ticker','date']).reset_index(drop=True)
 ref=pd.read_csv(P/'g006/parts/a558/sources.csv');ref=ref[ref.end==f'{y}-12-31'].set_index('ticker')
 assert set(X.ticker)==set(NAMES) and X.date.dt.year.between(2014,y).all() and not X.duplicated(['ticker','date']).any()
 for name in NAMES:
  frame=X[X.ticker==name]
  value=hashlib.sha256(pd.util.hash_pandas_object(frame,index=False).to_numpy().tobytes()).hexdigest()
  assert value==ref.loc[name,'source_sha']
  INPUT.append(dict(year=y,ticker=name,n=len(frame),sha=value))
 return [(a,X[X.ticker==i].rv.to_numpy(float),X[X.ticker==i].jump.to_numpy(float)) for a,i in zip([d for d,_ in axis(X)],NAMES)]
def precheck(save=False):
 assert 'Ran 24 tests' in (D/'TEST635_0.txt').read_text() and '\nOK\n' in (D/'TEST635_0.txt').read_text()
 entries=[];failure=[];cuts=0
 for br,y in [('full',2016),('T2019',2018)]:

  raw=read(y);all_days=np.unique(raw.loc[raw.date.dt.year.between(2015,y-1),'date'].to_numpy(dtype='datetime64[D]'))
  data=axis(raw.loc[raw.date.dt.year<y])
  assert all((y0[d0<np.datetime64("2014-10-01")]>0).sum()>=22 for d0,y0 in data)
  for h in H:
   n=k=m=t=0;ok=[];outer=[];first=[None]*17;past=0;feedback=[];known=set()
   for b in blocks(y)[:-1]:
    days=np.unique(raw.loc[raw.date.between(b.start_time,b.end_time),'date'].to_numpy(dtype='datetime64[D]'))
    d,r,z,count=support(data,days,h)
    if str(b)!='2014Q4':
     ok.append(min(n,m)>=22 and count>0)
     ready=calendar(data,days)[0]
     tri,opened,closed,stamp=calendar631(data,days,all_days)
     valid=opened>=2
     for lim in [1,len(days)]:
      end=days[lim-1]
      short=[(ds[ds<end].copy(),yy[ds<end].copy()) for ds,yy in data]
      j=all_days[all_days<end].copy()
      a,b0,c0,d0=calendar631(short,days[:lim],j)
      for new,old in zip((a,b0,c0,d0),(tri[tri[:,1]<end],opened[:lim],closed[:lim],stamp[:lim])):np.testing.assert_array_equal(new,old)
      ans=events(short,np.append(j,end))
      want=np.array([(day,ans[1][day]) for day in sorted(ans[1])],dtype='datetime64[D]').reshape(-1,2)
      np.testing.assert_array_equal(a,want)
      cuts+=1
     available=[];recent=[];starts=set();pos=[];met=[];new=set()
     for i,(ds,yy) in enumerate(data):
      ids=np.flatnonzero((ds>=days[0])&(ds<=days[-1]))
      use=valid[days.searchsorted(ds[ids[:-h]]),i]
      starts.update(ds[ids[:-h][(yy[ids[h:]]>=0)&use]])
      pos.append(int(sum((yy[ids[h:]]>0)&use)))
      o=opened[days.searchsorted(ds[ids[:-h]]),i]
      safe=np.isin(o,[k for name,k in known if name==i])
      met.append(int(sum((yy[ids[h:]]>0)&use&safe)))
      new.update((i,k) for k in o[use&(yy[ids[h:]]>=0)])
      req=ids[ready[days.searchsorted(ds[ids])]]
      req=req[req+h<len(ds)]
      j=req[yy[req+h]>=0]
      if len(j) and first[i] is None:first[i]=ds[j[0]+h]
      tag=j[(yy[j+h]>0)&(ds[j+h]<=days[-1])]
      available.append(sum(ds[tag]>first[i]) if first[i] is not None else 0)
      recent.append(sum(ds[tag]>ds[j[0]+h]) if len(j) else 0)
     known.update(new)
     outer.append(ok[-1] and min(available)>0)
     feedback.append(outer[-1] and past>=22 and min(pos)>0 and min(met)>0)
     entries.append(dict(known=min(met),prior=past,opened=min(pos),feedback=feedback[-1],history=t,minimum=min(available),names=sum(a>0 for a in available),local=sum(a>0 for a in recent),second=outer[-1],branch=br,block=str(b),h=h,dates=n,rows=k,pairs=m,transitions=z,ready=count,active=ok[-1]))
     t+=count;past+=len(starts)
    n+=d;k+=r;m+=z
   print('support',br,h,sum(ok),sum(outer),sum(feedback),len(ok),flush=True)
   for level,flags in enumerate((ok,outer,feedback),1):
    try:gate(flags)
    except ValueError:failure.append((br,h,level,sum(flags)))
 tab=pd.DataFrame(entries).to_csv(index=False)
 if save:write('support',entries)
 assert (D/'support635.csv').read_text()==tab
 if save:write('support_input',INPUT)
 INPUT.clear()
 print('Physical dates',cuts,'failed support',failure)
 if failure:
  if save:return
  raise ValueError('Insufficient support')

def generate(save=False,features=False,pairs=False,diagnose=False):
 precheck()
 import run618
 capture=pd.read_csv(D/'freeze618.csv',dtype={'block':str}).set_index(['branch','block','h','rule']).sha256.to_dict()
 sup=pd.read_csv(D/'support635.csv').set_index(['branch','block','h'])
 scores=[];cells=[];params=[];counts=[];feat=[];opened=[];freeze=[];duplicate={};last=None;summary=[]
 prev=pd.read_csv(D/"freeze624.csv",dtype={"block":str}).set_index(["branch","block","h","rule"]).sha256.to_dict()
 for meta,days,block,axes,pack,parent in run618.generate(False):
  br,blk=meta.values();c=days[0]
  if last!=br:
   alljump=jump_series(2016 if br=='full' else 2018)
   mem={h:[] for h in H};last=br;issues=np.array([],dtype='datetime64[D]')
   issued={g:np.empty((0,17,5)) for g in (1,)}
  if len(issues):assert issues[-1]<c
  issues=np.r_[issues,days]
  for g in issued:issued[g]=np.concatenate([issued[g],parent[g][:,:,[0,1,2,3,5]]])
  jump=[tuple(v[d<=days[-1]].copy() for v in (d,y,jmp)) for d,y,jmp in alljump]
  base,stamp,tri=globals()['features'](axes,days,issues,issued,jump)
  if save:
   print('block',br,blk,flush=True)
   cuts=[]
   for n in (1,len(days)):
    s=days[n-1]
    ax=[(ds[ds<s].copy(),y[ds<s].copy()) for ds,y in axes]
    mark=issues<s
    js=[tuple(v[d<s].copy() for v in (d,y,jmp)) for d,y,jmp in jump]
    a,st,pair=globals()['features'](ax,days[:n],issues[mark].copy(),{g:z[mark].copy() for g,z in issued.items()},js)
    np.testing.assert_array_equal(a,base[:n])
    np.testing.assert_array_equal(st,stamp[:n])
    np.testing.assert_array_equal(pair,tri[tri[:,1]<s])
    cuts.append((n,a))
   answer=events(axes,issues)
   expected=np.array([(j,answer[1][j]) for j in sorted(answer[1])],dtype='datetime64[D]').reshape(-1,2)
   np.testing.assert_array_equal(tri,expected)
   o,p=base[:,:,0],base[:,:,1]
   for j,s in enumerate(days):
    for i,name in enumerate(NAMES):
     opened.append(dict(**meta,s=str(s),ticker=name,O=int(base[j,i,0]),P=int(base[j,i,1]),**dict(zip(['oj','ov','pj','pv'],map(str,stamp[j,i])))))
  F={}
  for h in H:
   key=dict(**meta,h=h);path=parent[h][:,:,[0,1,2,3,5]]
   for j,r in enumerate(RULES[:5]):assert sha(path[:,:,j])==capture[br,blk,h,r]
   beta=solve(mem[h],c,key,params)
   if 'Q' in blk:assert params[-1]['N']==sup.loc[(br,blk,h),'prior']
   x,F[h]=predict(path,base,beta)
   if save:summary.append(dict(**key,origins=len(tri),first=len(set(tri[:,1])),active=(o>=2).sum(),P=x[:,:,2].sum(),I=x[:,:,4].sum(),B=x[:,:,6].sum()))
   feat.append(dict(**key,days=len(days),sha256=sha(x)))
   if features:yield x
   if save:
    for n,a in cuts:
     z,f=predict(path[:n],a,beta)
     np.testing.assert_array_equal(z,x[:n]);np.testing.assert_array_equal(f,F[h][:n])
   for j,r in enumerate(RULES):
    f=F[h][:,:,j];digest=sha(f)
    if j<5:assert prev[br,blk,h,r]==digest
    assert duplicate.setdefault((blk,h,r),digest)==digest
    freeze.append(dict(**key,rule=r,days=len(days),sha256=digest))
    if save and j>=5:
     ref=path[:,:,1]
     dif=(abs(f-ref)>1.e-14+1.e-10*abs(ref)).sum(0)
     for i,name in enumerate(NAMES):counts.append(dict(**key,rule=r,ticker=name,different=dif[i]))
   if save:pd.DataFrame(freeze[-23:]).to_csv(D/'freeze635.csv',mode='x' if len(freeze)==23 else 'a',header=len(freeze)==23,index=False)
   if 'Q' in blk:mem[h].append(labels(axes,days,h,x,path,jump))
   if diagnose and 'Q' not in blk:calibration(axes,days,h,base,path,jump,beta,key,cells,scores)
  if not features:yield meta,days,block,axes,pack,F
 if diagnose:
  write('events',cells);write('calibration',scores)
 assert len(freeze)==1242 and len(feat)==54
 if save:
  for tag,val in [('summary',summary),('opened',opened),('features',feat),('counts',counts),('params',params),('source',INPUT)]:write(tag,val);print(tag,len(val))
  print('PASS 1242 SHA, 270 reused outputs and 36 physical cuts')
if __name__=='__main__':list(generate(True))
