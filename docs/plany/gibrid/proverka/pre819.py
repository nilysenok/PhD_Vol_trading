from pre816 import *
from core819 import *
import sys
card='docs/plany/gibrid/kartochki/K822_krug819.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','8960523b4:'+card],cwd=D)
keys=['branch','block','h']
def archive():
 seal('SYNTH819.txt')
 assert (D/'TEST819_0.txt').read_text().endswith('OK\n')
 ref=D/'SHA816.txt'
 assert hashlib.sha256(ref.read_bytes()).hexdigest()=='d08890cfa74168ee3f72b0fabd2bcfca9cdd55fde53f130e0b4ed9213228d1ef'
 def verify(name):
  p=P/'early_816'/name
  assert hashlib.sha256(p.read_bytes()).hexdigest()+'  ../early_816/'+name in ref.read_text().splitlines()
  return load(p) if name.endswith('.csv') else p.read_text()
 ledger,support,params,switch,gate,storage=[verify(n) for n in ('ledger.csv','support.csv','params.csv','switches.csv','gate.csv','storage.txt')]
 assert len(gate)==6 and gate.passed.all()
 with (D/f'STREAM819_{sys.argv[1]}.txt').open('xb') as f:
  result=subprocess.run(['python3','-W','error','-m','models_v2.gl3v.gibrid.screen816','--release','--check','--stream'],cwd=repo,stdout=subprocess.PIPE,stderr=f,check=True)
 buf=result.stdout
 sha=hashlib.sha256(buf).hexdigest()
 assert len(buf)==22794960 and sha=='c55e1c463fcb2be9cefbe7d5a7acf9b25949281b041de0e05d63ec7dcc0027e3' and sha in storage
 pos=0;bank={}
 for t in ledger.itertuples():
  k=(t.branch,t.block,t.h,t.rule)
  a=np.frombuffer(buf,dtype='<f8',count=t.days*17,offset=pos).reshape(-1,17)
  assert digest(a)==t.sha256 and k not in bank
  bank[k]=a;pos+=a.nbytes
 assert pos==len(buf) and len(bank)==1998
 print('PASS archive',len(bank),pos,sha)
 return bank,support.fillna('').set_index(keys),params.set_index(keys+['rule','ticker']),switch.set_index(keys+['rule'])
def inputs():
 bank,support,_,_=archive()
 hist={}
 for old,meta,axes,s,f,anchors,y,v,ok,past,ct,ids,warm,sel in prepare():
  key=tuple(meta.values())
  assert support.loc[key].to_dict()=={k:r for k,r in old.items() if k not in meta}
  for j,name in enumerate(('B','XP','T','P','OR')):np.testing.assert_equal(bank[key+(name,)],anchors[:,:,j])
  T=bank[key+('T0',)]
  if meta['h']==1:
   x,stamp=build(s,axes)
   for k in (0,-1):
    sub=[(d[d<s[k]],q[d<s[k]]) for d,q in axes]
    xx,mm=build(s[[k]],sub)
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
  else:ds=t=i=np.empty(0,int);z=np.empty((0,19))
  ct,ids,varied,r=assess(i,z)
  days=len(np.unique(ds));names=np.count_nonzero(ct)
  ready=((y>0)&live).any(0).sum()
  warm=days>=22 and names==17 and len(ids)>=9 and varied==17 and r.min()>=9
  now=sel&live
  row=dict(**meta,days=days,n=len(i),names=names,last=str(max(t)) if len(t) else '',active_names=len(ids),varied=varied,c=r[0],d=r[1],l=r[2],ready=ready,active=int(warm and ready==17),sha256=sha)
  yield row,rows,meta,axes,s,anchors,T,x,live,i,z,y,v,now,ct,ids,warm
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
 f=D/f'{tag}819.csv'
 if f.exists():assert f.read_bytes()==buf
 else:f.write_bytes(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def run():
 p=[];t=[];g=[]
 for row,rows,meta,*_ in inputs():
  t.append(row)
  if meta['h']==1:p.extend(rows)
 for (br,h),group in pd.DataFrame(t).groupby(['branch','h']):
  a=group.active.to_numpy()
  g.append(dict(branch=br,h=h,wins=a[:-1].sum(),outer=a[-1],passed=int(a[-1] and 4*sum(a[:-1])>=3*(len(a)-1))))
 assert (len(p),len(t),len(g))==(306,54,6)
 output('history',p);output('support',t);output('gate',g)
 print('PASS')
if __name__=='__main__':run()
