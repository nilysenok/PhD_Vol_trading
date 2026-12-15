from run789 import *
from core791 import *
from core746 import label,H
from pre728 import source
card='docs/plany/gibrid/kartochki/K794_krug791.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','757187e10:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}791.csv'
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
 seal('SYNTH791.txt');seal('FREEZE789.txt');seal('FREEZE790.txt')
 assert (D/'TEST791_0.txt').read_text().endswith('OK\n')
 e=load(D/'gate790.csv').query("channel=='E'")
 assert len(e)==6 and e.outer.all() and (e.quarters>=np.where(e.branch=='full',3,9)).all()
 orig=load(D/'files789.csv').set_index('branch')
 ref=load(D/'detail789.csv').set_index(['branch','block','ticker','rule'])
 INPUT.clear();past=None
 for br,year in [('full',2016),('T2019',2018)]:
  raw,rec=inputs(year)
  hs=[matrix(*r) for r in rec]
  assert hashlib.sha256(np.concatenate(hs).tobytes()).hexdigest()==orig.at[br,'sha256']
  if past:
   for (ds,z),r,u in zip(past,rec,hs):
    np.testing.assert_equal(ds,r[0][:len(ds)]);np.testing.assert_equal(z,u[:len(ds)])
  past=[(r[0],z) for r,z in zip(rec,hs)]
  stored=INPUT.copy();INPUT.clear()
  axes,seq,a=source(year,br)
  pd.testing.assert_frame_equal(raw,a,check_exact=True)
  INPUT.clear();INPUT.extend(stored)
  old={h:[] for h in H}
  for b,s,F0 in seq:
   data=[];weights=[]
   for (d,t,p,y,nm),z in zip(rec,hs):
    u,x,idx=pull(d,z,s)
    for k in [0,-1]:
     j=d.searchsorted(s[k]);l=t.searchsorted(s[k])
     q=matrix(d[:j],t[:l],p[:l],y[:j],nm)
     np.testing.assert_equal(z[:j],q);np.testing.assert_equal(u[k],q[-1])
    train=chosen(z[d<s[0]]);w=fit(train)[0]
    for key,vv in w.items():
     row=ref.loc[br,b,nm,key]
     assert row.n==len(train) and row.weight==float(vv)
    weights.append(w);data.append((u,x,idx))
   u,x,idx=[np.stack(qq,axis=1) for qq in zip(*data)]
   sha=hashlib.sha256(u.tobytes()).hexdigest()
   live=u[:,:,0]>0
   for h in H:
    meta=dict(branch=br,block=b,h=h)
    y,v,m=label(raw,s,h)
    train=old[h]
    pastrows=None
    if train:
     pastrows=tuple(map(np.concatenate,zip(*train)))
     a,i,z,tt=pastrows[:4]
     days=len(np.unique(a));names=len(np.unique(i))
     assert max(tt)<s[0]
     last=str(max(tt))
    else:days=names=0;i=[];last=''
    varied=int(sum(np.ptp(z,axis=0)>1.e-10)) if days>=22 and names==17 else 0
    ready=int(((y>0)&live).any(0).sum())
    row=dict(**meta,days=days,n=len(i),names=names,last=last,ready=ready,varied=varied,active=int(varied==2 and ready==17),sha256=sha)
    yield row,meta,axes,s,x,F0[h],y,v,live,pastrows,weights
    if 'Q' in b:
     mask=live&m
     a,i=np.nonzero(mask)
     train.append((s[a],i,x[mask],v[mask],idx[mask],y[mask],F0[h][:,:,1][mask]))
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(D/'source636.csv'),check_exact=True)
def main():
 gate=[];support=[rec[0] for rec in prepare()]
 for (br,h),t in pd.DataFrame(support).groupby(['branch','h']):
  a=t.active.to_numpy()
  gate.append(dict(branch=br,h=h,wins=a[:-1].sum(),outer=a[-1],passed=int(a[-1] and 4*sum(a[:-1])>=3*(len(a)-1))))
 output('support',support);output('gate',gate);assert all(r['passed'] for r in gate)
 print('PASS')
if __name__=='__main__':main()
