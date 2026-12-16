from run808 import *
from core809 import *
from core746 import label,H
from pre728 import source,load
card='docs/plany/gibrid/kartochki/K812_krug809.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','26d927718:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}809.csv'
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
 seal('SYNTH809B.txt');seal('FREEZE801.txt')
 ledger=pd.read_csv(D/'ledger801.csv',usecols=['branch','block','h','rule','sha256','days'],dtype={'block':str}).set_index(['branch','block','h','rule'])
 seal('FREEZE808.txt')
 assert (D/'TEST809_1.txt').read_text().endswith('OK\n')
 ref=load(D/'blocks808.csv').set_index(['branch','block'])
 gate=load(D/'gate808.csv')
 assert len(gate)==6 and gate.passed.all()
 lastbr=None;cnt=0
 for key,s,z in history():
  br,b=key.values();stamp=hashlib.sha256(z.tobytes()).hexdigest()
  assert ref.at[(br,b),'sha256']==stamp
  cnt+=1
  if lastbr!=br:
   stored=INPUT.copy();INPUT.clear()
   axes,seq,raw=source(dict(full=2016,T2019=2018)[br],br)
   INPUT.clear();INPUT.extend(stored)
   orig={k:(ss,t) for k,ss,t in seq};old={h:[] for h in H}
   lastbr=br
  ss,F=orig[b]
  np.testing.assert_equal(s,ss)
  for k in [0,-1]:
   B=np.array([base(rv[ds<s[k]])[0] for ds,rv in axes])
   assert abs(B/F[1][k,:,0]-1).max()<1e-11
  x,ok=features(z,F[1][:,:,0])
  for k in [0,-1]:
   y0,o0=features(z[[k]],F[1][[k],:,0])
   np.testing.assert_equal(ok[k],o0[0])
   np.testing.assert_allclose(x[k],y0[0],rtol=0,atol=1.e-14)
  for h in H:
   meta=dict(**key,h=h)
   for rule,arr in [('B',F[h][:,:,0]),('XP',F[h][:,:,1])]:
    line=ledger.loc[tuple(meta.values())+(rule,)]
    assert line.days==len(s) and hashlib.sha256(arr.astype('<f8').tobytes()).hexdigest()==line.sha256
   y,v,m=label(raw,s,h)
   prior=old[h]
   past=None
   if prior:
    past=tuple(map(np.concatenate,zip(*prior)))
    days,i,j,t=past[:4]
    ndays=len(np.unique(days));names=len(np.unique(i))
    assert max(t)<s[0]
    last=str(max(t))
   else:ndays=names=0;last='';i=np.array([],int);j=np.empty((0,21))
   ct,ids,varied=layout(i,j)
   ready=int(((y>0)&ok).any(0).sum())
   warm=ndays>=22 and names==17 and len(ids)>=9 and varied==21
   row=dict(**meta,days=ndays,n=len(i),names=names,last=last,active_names=len(ids),varied=varied,ready=ready,active=int(warm and ready==17),sha256=stamp)
   yield row,meta,axes,s,x,F[h],y,v,ok,past,ct,ids,warm
   if 'Q' in b:
    mask=m&ok
    a,i=np.nonzero(mask)
    prior.append((s[a],i,x[mask],v[mask],y[mask],F[h][:,:,1][mask]))
 assert cnt==18
def main():
 gate=[];support=[rec[0] for rec in prepare()]
 for (br,h),t in pd.DataFrame(support).groupby(['branch','h']):
  a=t.active.to_numpy()
  gate.append(dict(branch=br,h=h,wins=a[:-1].sum(),outer=a[-1],passed=int(a[-1] and 4*sum(a[:-1])>=3*(len(a)-1))))
 output('support',support);output('gate',gate)
 print('PASS')
if __name__=='__main__':main()
