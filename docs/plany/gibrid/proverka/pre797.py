from run795 import *
from core797 import *
from core746 import label,H
from pre728 import source,load
card='docs/plany/gibrid/kartochki/K800_krug797.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','dc61634a8:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}797.csv'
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
 seal('SYNTH797.txt');seal('FREEZE795.txt')
 assert (D/'TEST797_0.txt').read_text().endswith('OK\n')
 ref=load(D/'blocks795.csv').set_index(['branch','block'])
 gate=load(D/'gate795.csv')
 assert len(gate)==6 and gate.passed.all()
 seal('PREFREEZE796.txt')
 prior_ref=load(D/'support796.csv').fillna('').set_index(['branch','block','h'])
 lastbr=None;cnt=0
 for key,info,s,z in history():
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
  d,u=calendar(raw)
  a,on=strength(d,u,s)
  for i in range(17):
   v=u.copy();v[:,i]=-1
   alt,off=strength(d,v,s)
   assert not off[:,i].any()
   np.testing.assert_allclose(a[:,i,2:],alt[:,i,2:],rtol=0,atol=1.e-14)
  for k in [0,-1]:
   ds,m=calendar(raw[raw.date<pd.Timestamp(s[k])])
   b0,o0=strength(ds,m,s[[k]])
   np.testing.assert_equal(b0[0],a[k]);np.testing.assert_equal(o0[0],on[k])
  x,ok=build(z,a)
  np.testing.assert_equal(ok,on)
  for h in H:
   meta=dict(**key,h=h)
   y,v,m=label(raw,s,h)
   prior=old[h]
   past=None
   if prior:
    past=tuple(map(np.concatenate,zip(*prior)))
    days,i,j,t=past[:4]
    ndays=len(np.unique(days));names=len(np.unique(i))
    assert max(t)<s[0]
    last=str(max(t))
   else:ndays=names=0;last='';i=np.array([],int);j=np.empty((0,24))
   ct,ids,varied=layout(i,j[:,:10])
   ready=int(((y>0)&ok).any(0).sum())
   warm=ndays>=22 and names==17 and len(ids)>=9 and varied==10
   row=dict(**meta,days=ndays,n=len(i),names=names,last=last,active_names=len(ids),varied=varied,ready=ready,active=int(warm and ready==17),sha256=stamp)
   assert prior_ref.loc[tuple(meta.values())].to_dict()=={k:r for k,r in row.items() if k not in meta}
   varied_new=np.zeros(8,bool)
   for k in ids:varied_new|=np.ptp(j[i==k,10:18],axis=0)>1e-12
   row.update(varied_new=int(varied_new.sum()),active_new=int(row['active'] and varied_new.all()))
   warm=warm and varied_new.all()
   yield row,meta,axes,s,x,F[h],y,v,ok,past,ct,ids,warm
   if 'Q' in b:
    mask=m&ok
    a,i=np.nonzero(mask)
    prior.append((s[a],i,x[mask],v[mask],y[mask],F[h][:,:,1][mask]))
 assert cnt==18
def main():
 gate=[];support=[rec[0] for rec in prepare()]
 for (br,h),t in pd.DataFrame(support).groupby(['branch','h']):
  a=t.active_new.to_numpy()
  gate.append(dict(branch=br,h=h,wins=a[:-1].sum(),outer=a[-1],passed=int(a[-1] and 4*sum(a[:-1])>=3*(len(a)-1))))
 output('support',support);output('gate',gate);assert all(r['passed'] for r in gate)
 print('PASS')
if __name__=='__main__':main()
