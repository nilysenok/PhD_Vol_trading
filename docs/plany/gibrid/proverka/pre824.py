from pre816 import *
from core821 import *
from core824 import *
import sys
card='docs/plany/gibrid/kartochki/K827_krug824.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','b73c6105c:'+card],cwd=D)
keys=['branch','block','h']
def archive():
 seal('SYNTH824.txt')
 assert (D/'TEST824_0.txt').read_text().endswith('OK\n')
 ref=D/'SHA821.txt'
 assert hashlib.sha256(ref.read_bytes()).hexdigest()=='fa5ba13edc695c402014e57235c37ccb14249f7c4de041d636b3ba7b3c0b7fa3'
 def verify(name):
  p=P/'early_821'/name
  assert hashlib.sha256(p.read_bytes()).hexdigest()+'  ../early_821/'+name in ref.read_text().splitlines()
  return load(p) if name.endswith('.csv') else p.read_text()
 ledger,support,history,gate,storage=[verify(n) for n in ('ledger.csv','support.csv','history.csv','gate.csv','storage.txt')]
 assert len(gate)==6 and gate.passed.all()
 with (D/f'STREAM824_{sys.argv[1]}.txt').open('xb') as f:
  result=subprocess.run(['python3','-W','error','-m','models_v2.gl3v.gibrid.screen821','--release','--check','--stream'],cwd=repo,stdout=subprocess.PIPE,stderr=f,check=True)
 buf=result.stdout
 sha=hashlib.sha256(buf).hexdigest()
 assert len(buf)==6160800 and sha=='a1d9f22aaa5aeab80c97f8f8ad25e0cb91df79b427c2c4c8df3b920f24ee210e' and sha in storage
 pos=0;bank={}
 for t in ledger.itertuples():
  k=(t.branch,t.block,t.h,t.rule)
  a=np.frombuffer(buf,dtype='<f8',count=t.days*17,offset=pos).reshape(-1,17)
  assert digest(a)==t.sha256 and k not in bank
  bank[k]=a;pos+=a.nbytes
 assert pos==len(buf) and len(bank)==540
 print('PASS archive',len(bank),pos,sha)
 return bank,support.fillna('').set_index(keys),history.set_index(keys+['ticker'])
def inputs():
 bank,support,history=archive()
 hist={}
 for old,meta,axes,s,f,anchors,y,v,ok,past,ct,ids,warm,sel in prepare():
  key=tuple(meta.values())
  if key[2]==1: stacked=[]
  for j,name in enumerate(('B','XP')):np.testing.assert_equal(bank[key+(name,)],anchors[:,:,j])
  basebank={r:bank[key+(r,)] for r in ['B','XP','T0','C_J','L_J','D','R']}
  if meta['h']==1:
   x,stamp=matrix25(s,axes)
   for k in (0,-1):
    sub=[(d[d<s[k]],q[d<s[k]]) for d,q in axes]
    xx,mm=matrix25(s[[k]],sub)
    np.testing.assert_equal(xx,x[[k]]);np.testing.assert_equal(mm,stamp[[k]])
   live=ok&(stamp[:,:,29]>=0)
   mask=np.full((len(s),17,31),-1,dtype='<i8')
   mask[:,:,:30]=stamp;mask[:,:,30]=np.where(stamp[:,:,29]>=0,live,-1)
   sha=digest(mask)
  now=sel&live
  assert sha==support.at[key,'sha256']
  stacked.append((basebank,y,v,now))
  if key[2]==22:yield key[:2],axes,s,x,live,sha,stacked,support,history
def output(tag,rec):
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 f=D/f'{tag}824.csv'
 if f.exists():assert f.read_bytes()==buf
 else:f.write_bytes(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def records():
 assert digest(np.frombuffer((D/'SHA820.txt').read_bytes(),dtype=np.uint8))=='52eeeddb459db3f5771d248185ad2b5965e8d3433a8c5668e10474d7c2e60539'
 seal('PREFREEZE820.txt')
 ref=load(D/'support820.csv').fillna('').set_index(keys+['channel'])
 gate=load(D/'gate820.csv')
 assert len(gate)==18 and gate.passed.all()
 for tag in ('gate','support'):
  assert hashlib.sha256((D/f'{tag}820.csv').read_bytes()).hexdigest()+'  '+tag+'820.csv' in (D/'SHA820.txt').read_text().splitlines()
 seal('FREEZE823.txt');seal('PREFREEZE821.txt')
 p823=load(D/'personal823.csv').set_index(keys+['ticker'])
 s823=load(D/'support823.csv').fillna('').set_index(keys)
 for (br,b),axes,s,x,live,sha,stack,orig,origHist in inputs():
  if b=='2015Q1':saved=[];allold=[]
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
  if saved:
   s0,z0,ok0=map(np.concatenate,zip(*allold))
   take=s0.searchsorted(ds)
   np.testing.assert_equal(s0[take],ds)
   assert ok0[take,i].all()
   full=np.stack([transform(z[i==k],z0[:,k],ok0[:,k]) for k in range(17)],axis=1)
   np.testing.assert_allclose(full[take,i],xtrain,rtol=0.,atol=1.e-10)
  curr=np.stack([transform(z[i==k],x[:,k],live[:,k]) for k in range(17)],axis=1)
  for end in (0,-1):
   for k in range(17):np.testing.assert_equal(transform(z[i==k],x[[end],k],live[[end],k]),curr[[end],k])
  for l,h in enumerate(H):
   at,y,v,now=stack[l]
   ready=((y>0)&live).any(0).sum()
   np.testing.assert_equal(at['B'],stack[0][0]['B'])
   for j,chan in enumerate(channels):
    oriented=np.count_nonzero(a[:,l,j])
    ok=days>=22 and names==17 and oriented>=9
    row=dict(branch=br,block=b,h=h,channel=chan,days=days,n=len(i),names=names,last=str(max(last)) if len(last) else '',distinct=d[:,j].sum(),oriented=oriented,ready=ready,active=int(ok and ready==17),sha256=sha)
    check=(br,b,h,chan)
    assert ref.loc[check].to_dict()=={key:val for key,val in row.items() if key not in keys+['channel']}
   warm=days>=22 and names==17 and active0.sum()>=9 and (np.count_nonzero(a[:,l],axis=0)>=9).all()
   active=active0&warm
   common,curv,oldgradient,beta=estimate(ds,ts[:,l],i,xtrain,rho[:,l],active)
   distinct=(abs(beta[:,2:]-beta[:,:1])>1e-12).any(2).sum(0)
   enough=int(sum(common>=22))
   meta=dict(branch=br,block=b,h=h)
   support=dict(**meta,days=days,n=len(i),names=names,last=row['last'],active_names=active0.sum(),common=enough,
                distinctP=distinct[0],distinctM=distinct[1],distinctR=distinct[2],ready=ready,active=int(warm and ready==17 and enough>=9 and min(distinct)>=9),sha256=sha)
   people=[]
   for k,name in enumerate(NAMES):
    detail=dict(**meta,ticker=name,rows=ct[k],active=int(active[k]),common=common[k],H=curv[k])
    for key,vec in zip('d'+methods,[oldgradient[k],*beta[k]]):
     for cname,q in zip(channels,vec):detail[key+cname]=q
    people.append(detail)
   key=(br,b,h)
   assert orig.loc[key].to_dict()=={k:q for k,q in support.items() if k not in keys}
   for k,val in s823.loc[key].items():
    if k in support:assert val==support[k]
   tc=pd.DataFrame(people).set_index(keys+['ticker'])
   pd.testing.assert_frame_equal(tc,origHist.loc[tc.index],check_exact=True)
   groups,ratio,post=grouping(ts[:,l],i,rho[:,l],xtrain,active)
   for design,signal,scale in [(xtrain,'Q',1.),(post,'X',2.)]:
    prior=p823.loc[tc.index,[signal+name for name in 'KGE']].to_numpy()
    np.testing.assert_allclose(prior,scale*gradient(design,i,ratio),atol=1e-9,rtol=1e-9)
   count=np.bincount(i[ratio>0],minlength=17)
   np.testing.assert_equal(count,p823.loc[tc.index,'same'].values)
   eligible=int(sum(count>=22))
   use=warm and eligible>=9 and min(s823.at[key,'Q'],s823.at[key,'X'])>=9
   w=active&use
   centered=morning(full,ok0&active)[1][take,i] if saved else xtrain
   pairs=[];hh=[];bb=[]
   for name,f in zip('QX',[xtrain,centered]):
    C,B,delta,limit=train(f,i,ratio if use else np.zeros_like(ratio),groups if use else [],w)
    hh.append(C);bb.append(B)
    pairs.append(dict(**meta,rule=name,days=len(groups) if use else 0,delta=delta,bound=limit))
   info=[]
   for k,name in enumerate(NAMES):
    detail=dict(**meta,ticker=name,rows=count[k])
    for ch,h0,b0 in zip('QX',hh,bb):
     detail[ch+'H']=h0[k]
     for code,num in zip('KGE',b0[k]):detail[ch+code]=num
    info.append(detail)
   nq,nx,nd=[int(sum(np.linalg.norm(val,axis=1)>1.e-12)) for val in [*bb,bb[0]-bb[1]]]
   record=dict(**meta,days=days,n=len(i),names=names,last=row['last'],eligible=eligible,q=nq,x=nx,different=nd,ready=ready,active=int(use and min(nq,nx,nd)>=9 and ready==17),sha256=sha)
   yield record,info,pairs,meta,axes,s,at,y,v,curr,live&w,np.stack(bb,axis=1)
  if 'Q' in b:
   allold.append((s,x,live))
   keep=np.logical_and.reduce([pair[3] for pair in stack])
   r,t=np.nonzero(keep)
   v1,v5,v22=[pair[2][keep] for pair in stack]
   assert ((s[r]<v1)&(v1<v5)&(v5<v22)&(v22<=s[-1])).all()
   data=np.column_stack([yy[keep]/at['L_J'][keep] for at,yy,_,_ in stack])
   saved.append((s[r],t,x[keep],data,np.column_stack([v1,v5,v22])))
if __name__=='__main__':
 t=[];p=[];g=[];r=[]
 for row,people,details,*_ in records():
  t.append(row);p.extend(people);r.extend(details)
 for (br,h),q in pd.DataFrame(t).groupby(['branch','h']):
  a=q.active.to_numpy()
  g.append(dict(branch=br,h=h,wins=a[:-1].sum(),outer=a[-1],passed=int(a[-1] and 4*sum(a[:-1])>=3*(len(a)-1))))
 assert (len(t),len(p),len(r),len(g))==(54,918,108,6)
 output('support',t);output('history',p);output('train',r);output('gate',g)
 print('PASS')
