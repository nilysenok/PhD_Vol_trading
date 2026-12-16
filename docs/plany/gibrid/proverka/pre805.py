from pre803 import *
from core805 import *
card='docs/plany/gibrid/kartochki/K808_krug805.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','be67e6bbb:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}805.csv'
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 if f.exists():assert f.read_bytes()==buf
 else:f.write_bytes(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def prepare():
 seal('SYNTH805.txt');seal('PREFREEZE801.txt');seal('FREEZE801.txt')
 assert (D/'TEST805_1.txt').read_text().endswith('OK\n')
 keys=['branch','block','h']
 ledger=pd.read_csv(D/'ledger801.csv',usecols=keys+['rule','sha256','days'],dtype={'block':str}).set_index(keys+['rule'])
 stored=archive()
 for meta,_,s,F,axes,raw in stored:
  for rule,arr in [('B',F[:,:,0]),('XP',F[:,:,1])]:
   line=ledger.loc[tuple(meta.values())+(rule,)]
   assert line.days==len(s) and hashlib.sha256(arr.astype('<f8').tobytes()).hexdigest()==line.sha256
  for ix in [0,-1]:
   b=np.array([base(rv[ds<s[ix]])[0] for ds,rv in axes])
   assert abs(b/F[ix,:,0]-1).max()<1e-11
 print('PASS 54 B, 54 XP, clock')
 past={}
 for meta,_,s,F,axes,raw in stored:
  br,b,h=meta.values()
  old=past.setdefault((br,h),[])
  ds,vals=table(old,s[0])
  people=[dict(**meta,ticker=nm,**vector(z[np.isfinite(z)])) for nm,z in zip(NAMES,vals.T)]
  n=len(ds);days=len(np.unique(ds));names=sum(r['n']>0 for r in people)
  ready=sum(r['ok'] for r in people)
  last=str(max(max(t[2]) for t in old)) if n else ''
  status=int(ready==17)
  sup=dict(**meta,days=days,n=n,names=names,last=last,ready=ready,active=status)
  y,v,m=label(raw,s,h)
  yield sup,people,(meta,s,F,axes,y,v,vals)
  if 'Q' in b:old.append(record(s,F,y,v,m))
def run():
 seal('FREEZE804.txt')
 gate=load(D/'decision804.csv');gate=gate[gate.rule=='JG']
 assert len(gate)==6 and gate.passed.all()
 p0=load(D/'personal804.csv')
 ref=p0[p0.source=='G'].set_index(['branch','block','h','ticker'])
 assert len(ref)==918
 L=[];A=[];R=[]
 for row,p,_ in prepare():
  L.append(row);A.extend(p)
 t=pd.DataFrame(A).set_index(['branch','block','h','ticker'])
 assert ref.index.equals(t.index)
 for k in ['n','ok','H','minus','plus']:
  diff=abs(t[k]-ref[k])
  print(k,diff.max())
  assert (diff==0).all() if k in ['n','ok'] else (diff<=1.e-11*np.maximum(1,abs(ref[k]))).all()
 for (br,h),g in pd.DataFrame(L).groupby(['branch','h']):
  a=g.active.to_numpy()
  R.append(dict(branch=br,h=h,wins=sum(a[:-1]),outer=int(a[-1]),passed=int(a[-1] and sum(a[:-1])*4>=3*(len(a)-1))))
 assert len(L)==54 and len(A)==918 and len(R)==6
 for tag,rec in [('support',L),('personal',A),('gate',R)]:output(tag,rec)
 print('PASS')
if __name__=='__main__':run()
