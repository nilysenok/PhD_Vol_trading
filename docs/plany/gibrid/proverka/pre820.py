from pre816 import *
from core820 import *
import sys
card='docs/plany/gibrid/kartochki/K823_krug820.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','d8cabb2fc:'+card],cwd=D)
keys=['branch','block','h']
def archive():
 seal('SYNTH820.txt')
 assert (D/'TEST820_0.txt').read_text().endswith('OK\n')
 ref=D/'SHA819_FINAL.txt'
 assert hashlib.sha256(ref.read_bytes()).hexdigest()=='b6bb4dce36d231bd6312eaaa417b5bc641bc626a7b94abddc8a71035fe440af7'
 def verify(name):
  p=P/'early_819'/name
  assert hashlib.sha256(p.read_bytes()).hexdigest()+'  ../early_819/'+name in ref.read_text().splitlines()
  return load(p) if name.endswith('.csv') else p.read_text()
 ledger,support,history,gate,storage=[verify(n) for n in ('ledger.csv','support.csv','history.csv','gate.csv','storage.txt')]
 assert len(gate)==6 and gate.passed.all()
 with (D/f'STREAM820_{sys.argv[1]}.txt').open('xb') as f:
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
def inputs():
 bank,support,history=archive()
 hist={}
 for old,meta,axes,s,f,anchors,y,v,ok,past,ct,ids,warm,sel in prepare():
  key=tuple(meta.values())
  if key[2]==1: stacked=[]
  for j,name in enumerate(('B','XP','T','P','OR')):np.testing.assert_equal(bank[key+(name,)],anchors[:,:,j])
  basebank={r:bank[key+(r,)] for r in ['B','XP','T0','C_J','L_J']}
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
   rows=[]
   for j,name in enumerate(NAMES):
    m=stamp[:,j];a=m[m[:,29]>=0];n=len(a)
    rows.append(dict(branch=key[0],block=key[1],ticker=name,days=len(s),complete=n,ties=a[:,29].sum(),ready=live[:,j].sum(),first=a[:,0].min() if n else -1,last=a[:,26].max() if n else -1))
  assert np.array_equal(live,ok&(stamp[:,:,29]>=0))
  prior=hist.setdefault((meta['branch'],meta['h']),[])
  if prior:
   ds,i,z,t=map(np.concatenate,zip(*prior))
   assert (ds<t).all() and (t<s[0]).all()
  else:ds=t=i=np.empty(0,int);z=np.empty((0,25))
  ct,ids,varied,r=assess(i,z[:,:19])
  days=len(np.unique(ds));names=np.count_nonzero(ct)
  ready=((y>0)&live).any(0).sum()
  warm=days>=22 and names==17 and len(ids)>=9 and varied==17 and r.min()>=9
  now=sel&live
  row=dict(**meta,days=days,n=len(i),names=names,last=str(max(t)) if len(t) else '',active_names=len(ids),varied=varied,c=r[0],d=r[1],l=r[2],ready=ready,active=int(warm and ready==17),sha256=sha)
  assert support.loc[key].to_dict()=={k:r for k,r in row.items() if k not in meta}
  if key[2]==1:
   subset=history[(history.branch==key[0])&(history.block==key[1])]
   pd.testing.assert_frame_equal(pd.DataFrame(rows),subset.reset_index(drop=True),check_exact=True)
  stacked.append((basebank,y,v,now))
  if key[2]==22:yield key[:2],axes,s,x,live,sha,stacked
  if 'Q' in meta['block']:
   a,b=np.nonzero(now)
   prior.append((s[a],b,x[now],v[now]))
def output(tag,rec):
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 f=D/f'{tag}820.csv'
 if f.exists():assert f.read_bytes()==buf
 else:f.write_bytes(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def records():
 for (br,b),axes,s,x,live,sha,stack in inputs():
  if b=='2015Q1':saved=[]
  if saved:
   ds,i,z,rho,last=map(np.concatenate,zip(*saved))
   assert (ds<last).all() and (last<s[0]).all()
  else:
   ds=i=last=np.empty(0,int);z=np.empty((0,25));rho=np.empty((0,3))
  days=len(np.unique(ds));ct=np.bincount(i,minlength=17);names=np.count_nonzero(ct)
  d,a,u,c=map(np.stack,zip(*(orient(z[i==k],rho[i==k],x[:,k],live[:,k]) for k in range(17))))
  for l,h in enumerate(H):
   at,y,v,now=stack[l]
   ready=((y>0)&live).any(0).sum()
   np.testing.assert_equal(at['B'],stack[0][0]['B'])
   for j,chan in enumerate(channels):
    oriented=np.count_nonzero(a[:,l,j])
    ok=days>=22 and names==17 and oriented>=9
    row=dict(branch=br,block=b,h=h,channel=chan,days=days,n=len(i),names=names,last=str(max(last)) if len(last) else '',distinct=d[:,j].sum(),oriented=oriented,ready=ready,active=int(ok and ready==17),sha256=sha)
    yield row,axes,s,stack,l,j,ct,a,u,c,ok
  if 'Q' in b:
   keep=np.logical_and.reduce([pair[3] for pair in stack])
   r,t=np.nonzero(keep)
   v1,v5,v22=[pair[2][keep] for pair in stack]
   assert ((s[r]<v1)&(v1<v5)&(v5<v22)&(v22<=s[-1])).all()
   data=np.column_stack([yy[keep]/at['L_J'][keep] for at,yy,_,_ in stack])
   saved.append((s[r],t,x[keep],data,v22))
def gates(rows,criterion):
 ret=[]
 for (br,h,c),q in pd.DataFrame(rows).groupby(['branch','h','channel'],sort=False):
  a=q[criterion].to_numpy()
  ret.append(dict(branch=br,h=h,channel=c,wins=a[:-1].sum(),outer=a[-1],passed=int(a[-1] and 4*sum(a[:-1])>=3*(len(a)-1))))
 return ret
if __name__=='__main__':
 t=[q[0] for q in records()]
 g=gates(t,'active')
 assert (len(t),len(g))==(162,18)
 output('support',t);output('gate',g)
 print('PASS')
