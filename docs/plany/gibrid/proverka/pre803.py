from pre801 import *
from core803 import *
card='docs/plany/gibrid/kartochki/K806_krug803.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','e2870c145:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}803.csv'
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
 seal('SYNTH803.txt');seal('PREFREEZE801.txt');seal('FREEZE801.txt')
 assert (D/'TEST803_0.txt').read_text().endswith('OK\n')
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
  people=[dict(**meta,**stats(vals,i)) for i in range(17)]
  n=len(ds);days=len(np.unique(ds));names=sum(r['n']>0 for r in people)
  ready=sum(r['ready'] for r in people);tail=sum(r['ready']*(r['k']>0) for r in people)
  last=str(max(max(t[2]) for t in old)) if n else ''
  status=int(days>=22 and names==17 and tail>=9)
  sup=dict(**meta,days=days,n=n,names=names,last=last,ready=ready,tail=tail,active=status)
  y,v,m=label(raw,s,h)
  yield sup,people,(meta,s,F,axes,y,v,vals)
  if 'Q' in b:old.append(record(s,F,y,v,m))
def run():
 L=[];A=[];R=[]
 for row,p,_ in prepare():
  L.append(row);A.extend(p)
 for (br,h),g in pd.DataFrame(L).groupby(['branch','h']):
  a=g.active.to_numpy()
  R.append(dict(branch=br,h=h,wins=sum(a[:-1]),outer=int(a[-1]),passed=int(a[-1] and sum(a[:-1])*4>=3*(len(a)-1))))
 assert len(L)==54 and len(A)==918 and len(R)==6
 for tag,rec in [('support',L),('personal',A),('gate',R)]:output(tag,rec)
 print('PASS')
if __name__=='__main__':run()
