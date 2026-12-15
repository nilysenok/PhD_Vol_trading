from run789 import *
from core791 import *
from core746 import label,H
from pre728 import source
card='docs/plany/gibrid/kartochki/K794_krug791.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','757187e10:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}793.csv'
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
    yield row,meta,axes,pastrows,hs
    if 'Q' in b:
     mask=live&m
     a,i=np.nonzero(mask)
     train.append((s[a],i,x[mask],v[mask],idx[mask],y[mask],F0[h][:,:,1][mask]))
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(D/'source636.csv'),check_exact=True)
from core792 import panel,scatter
card='docs/plany/gibrid/kartochki/K795_krug792.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','630222883:'+card],cwd=D)
from core793 import donors
card='docs/plany/gibrid/kartochki/K796_krug793.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','7321fa11f:'+card],cwd=D)
def control(tag,rec):
 a=pd.DataFrame(rec).astype(str)
 b=pd.read_csv(D/f'{tag}792.csv',dtype=str)
 pd.testing.assert_frame_equal(a,b,check_exact=True)
 print('prior',tag,len(a))
def run():
 seal('FREEZE792.txt');seal('SYNTH792.txt')
 det=[];tab=[];status=[]
 seal('SYNTH793.txt');seal('PREFREEZE791.txt')
 assert (D/'TEST793_0.txt').read_text().endswith('OK\n')
 ref=load(D/'support791.csv').fillna('').set_index(['branch','block','h'])
 assert len(ref)==54
 gate=load(D/'gate791.csv').set_index(['branch','h'])
 assert len(gate)==6 and gate.passed.all()
 for key,v in gate.iterrows():
  q=ref.xs(key,level=['branch','h']).active
  assert q.sum()==v.wins+v.outer and q.iloc[-1]==v.outer and v.wins*4>=3*(len(q)-1)
 detail=[];summary=[];results=[]
 for row,meta,axes,past,hs in prepare():
  assert ref.loc[tuple(meta.values())].to_dict()=={k:r for k,r in row.items() if k not in meta}
  allm=[]
  for j,((d,_),matrix) in enumerate(zip(axes,hs)):
   if past is None:
    allm.append(scatter([],[]));continue
   sel=past[1]==j
   t,pos,y,xp=[a[sel] for a in past[3:]]
   assert (d[pos]<past[0][sel]).all() and (pos>=22).all() and (t>past[0][sel]).all()
   data=[(r,c,v,f) for (_,_,r,c),v,f in zip(matrix[pos].tolist(),y.tolist(),xp.tolist())]
   dates=np.column_stack([d[pos[:,None]-np.arange(23)],t]).astype(int).tolist()
   allm.append(scatter(data,dates))
  per,out=panel(allm)
  rr,tt=donors(allm)
  for nm,u in zip(NAMES,rr):
   for k,r in u.items():
    assert all(r[j]==out['S'][j] for j in ['num','den','vertices'] if k=='S')
    det.append(dict(**meta,ticker=nm,channel=k,**r))
  for k,r in tt.items():
   tab.append(dict(**meta,channel=k,**r))
   ok=int(r['ready']==17)
   status.append(dict(**meta,channel=k,ok=ok,win=int(ok and r['transfer']>=9)))
  detail.extend(dict(**meta,ticker=nm,**q) for nm,q in zip(NAMES,per))
  summary.extend(dict(**meta,channel=k,**q) for k,q in out.items())
  for k,q in out.items():
   ok=int(q['ready']==17 and row['days']>=22 and row['names']==17 and row['varied']==2)
   assert ok==int(q['ready']==17 and row['active'])
   results.append(dict(**meta,channel=k,ok=ok,win=ok*q['strict']))
 gates=[]
 for (br,h,k),t in pd.DataFrame(results).groupby(['branch','h','channel']):
  a=t.ok.to_numpy();b=t.win.to_numpy()
  gates.append(dict(branch=br,h=h,channel=k,quarters=sum(a[:-1]),wins=sum(b[:-1]),outer=a[-1],success=b[-1],passed=int(b[-1] and sum(b[:-1])*4>=3*(len(b)-1))))
 assert len(detail)==918 and len(summary)==162 and len(gates)==18
 for tag,rec in [('detail',detail),('summary',summary),('gate',gates)]:control(tag,rec)
 gates=[]
 for (br,h,k),t in pd.DataFrame(status).groupby(['branch','h','channel']):
  a=t.ok.to_numpy();b=t.win.to_numpy()
  gates.append(dict(branch=br,h=h,channel=k,quarters=sum(a[:-1]),wins=sum(b[:-1]),outer=a[-1],success=b[-1],passed=int(b[-1] and sum(b[:-1])*4>=3*(len(b)-1))))
 assert len(det)==3672 and len(tab)==216 and len(gates)==24
 for tag,rec in [('detail',det),('summary',tab),('gate',gates)]:output(tag,rec)
 print('PASS')
if __name__=='__main__':run()
