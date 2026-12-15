from run799 import *
from core800 import *
from pre728 import source
card='docs/plany/gibrid/kartochki/K803_krug800.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','e90b24535:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}800.csv'
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 if f.exists():assert f.read_bytes()==buf
 else:f.write_bytes(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def archive():
 seal('SYNTH800.txt');seal('FREEZE799.txt')
 for f in ['TEST800_0.txt','CLOCK800_0.txt']:assert (D/f).read_text().endswith('OK\n')
 ref=load(D/'blocks799.csv').set_index(['branch','block','h'])
 g=load(D/'gate799.csv'); assert len(g)==18 and g.passed.all()
 src=load(D/'source636.csv');INPUT.clear();stored=[];count=0;err=0.
 for br,year in [('full',2016),('T2019',2018)]:
  raw,rec=inputs(year)
  save=INPUT.copy();INPUT.clear()
  axes,seq,rawB=source(year,br)
  pd.testing.assert_frame_equal(raw,rawB,check_exact=True)
  INPUT.clear();INPUT.extend(save)
  days=np.unique(raw.date.to_numpy(dtype='datetime64[D]'))
  s14=days[(days>=np.datetime64('2014-10-01'))&(days<np.datetime64('2015-01-01'))]
  bank=[(d,local(d,t,p)) for d,t,p,_,_ in rec]
  for b,s,F in [('2014Q4',s14,None),*seq]:
   z=np.stack([query(s,d,x) for d,x in bank],axis=1)
   for k in [0,-1]:
    def past(d,t,p,rv,name):
     i=d.searchsorted(s[k]);j=t.searchsorted(s[k])
     return query(s[[k]],d[:i],local(d[:i],t[:j],p[:j]))[0]
    np.testing.assert_equal(z[k],np.stack([past(*r) for r in rec]))
   stamp=hashlib.sha256(z.tobytes()).hexdigest()
   bt=np.array([[base(rv[:ix]) for ix in ds.searchsorted(s)] for ds,rv in axes]).transpose(1,0,2)
   B=bt[:,:,0];state=bt[:,:,1].astype(int)
   if F:
    for h in H:
     assert ref.at[(br,b,h),'sha256']==stamp and ref.at[(br,b,h),'days']==len(s)
     count+=1
     err=max(err,abs(B/F[h][:,:,0]-1).max())
   stored.append((br,b,s,F,z,stamp,B,state,raw))
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),src,check_exact=True)
 assert count==54 and err<1.e-11
 print('PASS K802',count,'PASS B',err)
 return stored
def prepare():
 for br,b,s,F,z,stamp,B,state,raw in archive():
  if not F:old={h:[] for h in H}
  for h in H:
   y,v,m=label(raw,s,h)
   x,live=[np.stack(cols,axis=1) for cols in zip(*(features(z[:,i],h) for i in range(17)))]
   if F:
    ds,ids,tr,ts,ys,bs=map(np.concatenate,zip(*old[h]))
    assert np.all(ds<ts) and np.all(ts<s[0])
    key=dict(branch=br,block=b,h=h)
    personal=[];rows=[];pack=[]
    for i,nm in enumerate(NAMES):
     j=ids==i
     desc,items,xold,xnew=check(tr[j],x[:,i])
     personal.append(dict(**key,ticker=nm,**desc))
     rows.extend(dict(**key,ticker=nm,**r) for r in items)
     xnew[~live[:,i]]=0
     pack.append((desc['ok'],xold,xnew,ys[j],bs[j]))
    d=len(np.unique(ds));na=len(np.unique(ids));an=sum(r['ok'] for r in personal)
    ready=int(((y>0)&live).any(0).sum());warm=d>=22 and na==17 and an>=9
    sup=dict(**key,days=d,n=len(ids),names=na,last=str(max(ts)) if len(ts) else '',active_names=an,ready=ready,active=int(warm and ready==17),sha256=stamp)
    yield sup,personal,rows,(key,s,F[h],state,y,v,pack,warm)
   if 'Q' in b:
    mask=m&live;a,i=np.nonzero(mask)
    old[h].append((s[a],i,x[mask],v[mask],y[mask],B[mask]))
def run():
 supp=[];people=[];table=[];gate=[]
 for row,p,t,_ in prepare():
  supp.append(row);people.extend(p);table.extend(t)
 for (br,h),g in pd.DataFrame(supp).groupby(['branch','h']):
  a=g.active.to_numpy()
  gate.append(dict(branch=br,h=h,wins=sum(a[:-1]),outer=int(a[-1]),passed=int(a[-1] and sum(a[:-1])*4>=3*(len(a)-1))))
 for tag,rec in [('support',supp),('gate',gate),('personal',people),('residual',table)]:output(tag,rec)
 print('PASS')
if __name__=='__main__':run()
