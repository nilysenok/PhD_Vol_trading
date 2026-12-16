from pre816 import *
from core823 import *
import sys
card='docs/plany/gibrid/kartochki/K826_krug823.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','556c43666:'+card],cwd=D)
keys=['branch','block','h']
def archive():
 seal('SYNTH823.txt')
 assert (D/'TEST823_0.txt').read_text().endswith('OK\n')
 ref=D/'SHA819_FINAL.txt'
 assert hashlib.sha256(ref.read_bytes()).hexdigest()=='b6bb4dce36d231bd6312eaaa417b5bc641bc626a7b94abddc8a71035fe440af7'
 def verify(name):
  p=P/'early_819'/name
  assert hashlib.sha256(p.read_bytes()).hexdigest()+'  ../early_819/'+name in ref.read_text().splitlines()
  return load(p) if name.endswith('.csv') else p.read_text()
 ledger,support,history,gate,storage=[verify(n) for n in ('ledger.csv','support.csv','history.csv','gate.csv','storage.txt')]
 assert len(gate)==6 and gate.passed.all()
 with (D/f'STREAM823_{sys.argv[1]}.txt').open('xb') as f:
  result=subprocess.run(['python3','-W','error','-m','models_v2.gl3v.gibrid.screen819','--release','--check','--stream'],cwd=repo,stdout=subprocess.PIPE,stderr=f,check=True)
 buf=result.stdout
 sha=hashlib.sha256(buf).hexdigest()
 assert len(buf)==16634160 and sha=='5758bdd354e2e76d5b04be6e11777752be8729fd25e6e0054a31d58345d691be' and sha in storage
 pos=0;bank={}
 for t in ledger.itertuples():
  k=(t.branch,t.block,t.h,t.rule)
  a=np.frombuffer(buf,dtype='<f8',count=t.days*17,offset=pos).reshape(-1,17)
  assert digest(a)==t.sha256 and k not in bank
  bank[k]=a;pos+=a.nbytes
 assert pos==len(buf) and len(bank)==1458
 print('PASS archive',len(bank),pos,sha)
 return bank,support.fillna('').set_index(keys),history
def output(tag,rec):
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 f=D/f'{tag}823.csv'
 if f.exists():assert f.read_bytes()==buf
 else:f.write_bytes(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
from core592 import axis
def inputs():
 bank,support,history=archive()
 seal('PREFREEZE821.txt')
 for br,cut in [('full',2016),('T2019',2018)]:
  path=repo.parent/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
  filters=[('date','>=',pd.Timestamp(2014,1,1)),('date','<',pd.Timestamp(cut,1,1)),('ticker','in',list(NAMES))]
  raw=pd.read_parquet(path,columns=['ticker','date','rv'],filters=filters).sort_values(['ticker','date']).reset_index(drop=True)
  assert raw.date.dt.year.between(2014,cut-1).all() and not raw.duplicated(['ticker','date']).any()
  print(br,raw.date.min(),raw.date.max(),len(raw),digest(pd.util.hash_pandas_object(raw,index=False).to_numpy()))
  axes=axis(raw)
  if cut==2016:first=raw
  else:pd.testing.assert_frame_equal(first,raw[raw.date.dt.year<2016].reset_index(drop=True),check_exact=True)
  days=np.sort(raw[raw.date.dt.year>=2015].date.unique()).astype('datetime64[D]')
  for period in pd.period_range('2015Q1',str(cut-1)+'Q4',freq='Q'):
   b=str(period);s=days[(days>=np.datetime64(period.start_time,'D'))&(days<=np.datetime64(period.end_time,'D'))]
   x,stamp=matrix25(s,axes)
   B=bank[br,b,1,'B'];X=bank[br,b,1,'XP']
   check=np.array([[base(rv[:ix])[0] for ix in ds.searchsorted(s)] for ds,rv in axes]).T
   np.testing.assert_allclose(check,B,atol=0.,rtol=1.e-9)
   status=matrix(*history20(s,axes),B,X)
   for k in (0,-1):
    sub=[(d[d<s[k]],q[d<s[k]]) for d,q in axes]
    xx,mm=matrix25(s[[k]],sub)
    np.testing.assert_equal(xx,x[[k]]);np.testing.assert_equal(mm,stamp[[k]])
    np.testing.assert_equal(status[[k]],matrix(*history20(s[[k]],sub),B[[k]],X[[k]]))
   live=(status[:,:,1]==2)&(stamp[:,:,29]>=0)
   mask=np.full((len(s),17,31),-1,dtype='<i8')
   mask[:,:,:30]=stamp;mask[:,:,30]=np.where(stamp[:,:,29]>=0,live,-1)
   sha=digest(mask)
   stack=[]
   for h in H:
    assert sha==support.at[(br,b,h),'sha256']
    np.testing.assert_equal(B,bank[br,b,h,'B'])
    y,v,train=label(raw,s,h)
    stack.append((dict(B=B,L_J=bank[br,b,h,'L_J']),y,v,train&live))
   yield (br,b),s,x,live,sha,stack
  yield (br,str(cut)),np.array([np.datetime64(f'{cut}-01-01')]),np.zeros((1,17,25)),np.zeros((1,17),bool),support.at[(br,str(cut),1),'sha256'],None
def records():
 assert digest(np.frombuffer((D/'SHA820.txt').read_bytes(),dtype=np.uint8))=='52eeeddb459db3f5771d248185ad2b5965e8d3433a8c5668e10474d7c2e60539'
 seal('PREFREEZE820.txt')
 ref=load(D/'support820.csv').fillna('').set_index(keys+['channel'])
 gate=load(D/'gate820.csv')
 assert len(gate)==18 and gate.passed.all()
 for tag in ('gate','support'):
  assert hashlib.sha256((D/f'{tag}820.csv').read_bytes()).hexdigest()+'  '+tag+'820.csv' in (D/'SHA820.txt').read_text().splitlines()
 old=load(D/'support821.csv').fillna('').set_index(keys)
 savedrows=[]
 for (br,b),s,x,live,sha,stack in inputs():
  if b=='2015Q1':saved=[]
  if saved:
   ds,i,z,rho,ts=map(np.concatenate,zip(*saved))
   last=ts[:,2]
   assert (ds<last).all() and (last<s[0]).all()
  else:
   ts=np.empty((0,3),int);ds=i=last=np.empty(0,int);z=np.empty((0,25));rho=np.empty((0,3))
  days=len(np.unique(ds));ct=np.bincount(i,minlength=17);names=np.count_nonzero(ct)
  d,a,u,c=map(np.stack,zip(*(orient(z[i==k],rho[i==k],x[:,k],live[:,k]) for k in range(17))))
  xtrain=np.zeros((len(i),3))
  for k in range(17):
   t=i==k
   xtrain[t]=orient(z[t],rho[t],z[t],np.ones(t.sum(),bool))[2]
  active0=(ct>=22)&d.all(1)
  for l,h in enumerate(H):
   ready=old.at[(br,b,h),'ready']
   if stack is not None:assert ready==((stack[l][1]>0)&live).any(0).sum()
   for j,chan in enumerate(channels):
    oriented=np.count_nonzero(a[:,l,j])
    ok=days>=22 and names==17 and oriented>=9
    row=dict(branch=br,block=b,h=h,channel=chan,days=days,n=len(i),names=names,last=str(max(last)) if len(last) else '',distinct=d[:,j].sum(),oriented=oriented,ready=ready,active=int(ok and ready==17),sha256=sha)
    check=(br,b,h,chan)
    assert ref.loc[check].to_dict()=={key:val for key,val in row.items() if key not in keys+['channel']}
   warm=days>=22 and names==17 and active0.sum()>=9 and (np.count_nonzero(a[:,l],axis=0)>=9).all()
   active=active0&warm
   common,curv,gradient,beta=estimate(ds,ts[:,l],i,xtrain,rho[:,l],active)
   distinct=(abs(beta[:,2:]-beta[:,:1])>1e-12).any(2).sum(0)
   enough=int(sum(common>=22))
   meta=dict(branch=br,block=b,h=h)
   support=dict(**meta,days=days,n=len(i),names=names,last=row['last'],active_names=active0.sum(),common=enough,
                distinctP=distinct[0],distinctM=distinct[1],distinctR=distinct[2],ready=ready,active=int(warm and ready==17 and enough>=9 and min(distinct)>=9),sha256=sha)
   people=[]
   for k,name in enumerate(NAMES):
    detail=dict(**meta,ticker=name,rows=ct[k],active=int(active[k]),common=common[k],H=curv[k])
    for key,vec in zip('d'+methods,[gradient[k],*beta[k]]):
     for cname,q in zip(channels,vec):detail[key+cname]=q
    people.append(detail)
   assert old.loc[(br,b,h)].to_dict()=={k:z0 for k,z0 in support.items() if k not in keys}
   savedrows.extend(people)
   yield support,people,meta,ds,ts[:,l],i,xtrain,rho[:,l],active
  if 'Q' in b:
   keep=np.logical_and.reduce([pair[3] for pair in stack])
   r,t=np.nonzero(keep)
   v1,v5,v22=[pair[2][keep] for pair in stack]
   assert ((s[r]<v1)&(v1<v5)&(v5<v22)&(v22<=s[-1])).all()
   data=np.column_stack([yy[keep]/at['L_J'][keep] for at,yy,_,_ in stack])
   saved.append((s[r],t,x[keep],data,np.column_stack([v1,v5,v22])))
 pd.testing.assert_frame_equal(pd.DataFrame(savedrows),load(D/'history821.csv'),check_exact=True)
 print('PASS 918+54 K824')
def run():
 p=[];t=[];g=[]
 for supp,old,meta,ds,ts,i,x,r,active in records():
  out,total=profile(ds,ts,i,x,r,active)
  for row,prev in zip(out,old):
   p.append(dict(**meta,ticker=prev['ticker'],rows=prev['rows'],active=prev['active'],**row))
  t.append(dict(**{k:supp[k] for k in 'branch block h days n names last active_names active'.split()},**total))
 for (br,h),q in pd.DataFrame(t).groupby(['branch','h']):
  for k in 'VQX':
   a=(q.active.to_numpy()*(q[k].to_numpy()>=9))
   g.append(dict(branch=br,h=h,channel=k,wins=sum(a[:-1]),outer=a[-1],passed=int(a[-1] and 4*sum(a[:-1])>=3*(len(a)-1))))
 assert (len(p),len(t),len(g))==(918,54,18)
 output('personal',p);output('support',t);output('gate',g)
 print('PASS')
if __name__=='__main__':run()
