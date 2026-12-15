from run787 import *
from core788 import *
from pre728 import source
from core592 import axis
card='docs/plany/gibrid/kartochki/K791_krug788.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','3de0ebd41:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}788.csv'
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
 seal('SYNTH788.txt');seal('FREEZE787.txt')
 assert (D/'TEST788_0.txt').read_text().endswith('OK\n')
 orig={}
 for tag in ['files','support','gate']:
  path=f'docs/plany/gibrid/early_787/{tag}.csv'
  assert (repo/path).read_bytes()==subprocess.check_output(['git','show','9c77b04ed:'+path],cwd=D)
  orig[tag]=load(repo/path)
 assert len(orig['gate'])==18 and orig['gate'].fpassed.all()
 INPUT.clear();past=None
 for br,year in [('full',2016),('T2019',2018)]:
  raw,rec=inputs(year)
  hs=[history(*r) for r in rec]
  sha=hashlib.sha256(np.concatenate([v for d,v in hs]).tobytes()).hexdigest()
  assert sha==orig['files'].set_index('branch').at[br,'sha256']
  ds=np.unique(raw.date.to_numpy(dtype='datetime64[D]'))
  x=np.zeros((len(ds),17,27),'<i8');Y=np.full((len(ds),17),np.nan)
  axes=axis(raw)
  for i,((d,u),(t,y)) in enumerate(zip(hs,axes)):
   np.testing.assert_equal(d,t);ix=ds.searchsorted(d)
   x[ix,i]=u;Y[ix,i]=y
  if past is not None:
   d,z,w=past
   for a,b in [(ds,d),(x,z),(Y,w)]:np.testing.assert_equal(a[:len(d)],b)
  past=ds,x,Y
  stored=INPUT.copy();INPUT.clear()
  _,seq,a=source(year,br)
  pd.testing.assert_frame_equal(raw,a,check_exact=True)
  INPUT.clear();INPUT.extend(stored)
  old={h:[] for h in H}
  for b,s,F0 in seq:
   sha=hashlib.sha256(query(hs,s).tobytes()).hexdigest()
   arr=orig['support'];assert set(arr[(arr.branch==br)&(arr.block==b)].sha256)=={sha}
   ix=ds.searchsorted(s);B=F0[1][:,:,0]
   live,xs=make(x,Y,ix,B)
   for k in [0,len(s)-1]:
    check_trim(rec,hs,s[k])
    lt,xx=make(x[:ix[k]],Y[:ix[k]],ix[[k]],B[[k]])
    np.testing.assert_equal(live[k],lt[0]);np.testing.assert_equal(xs[k],xx[0])
   for h in H:
    meta=dict(branch=br,block=b,h=h)
    np.testing.assert_equal(B,F0[h][:,:,0])
    y,v,m=label(raw,s,h)
    train=old[h]
    if train:
     a,i,w,z,tt=map(np.concatenate,zip(*train))
     days=len(np.unique(a));names=len(np.unique(i))
     assert max(tt)<s[0] and abs(sum(w.tolist())-days)<1.e-8
     last=str(max(tt))
    else:days=names=0;i=[];last=''
    fit=stats(z,w) if days>=22 and names==17 else None
    varied=int(sum(fit[5]>1.e-10)) if fit is not None else 0
    ready=int(((y>0)&live).any(0).sum())
    row=dict(**meta,days=days,n=len(i),names=names,last=last,ready=ready,varied=varied,active=int(varied==21 and ready==17),sha256=sha)
    mask=live&m
    yield row,meta,axes,s,xs,F0[h],y,v,live,mask,fit,(w,i) if fit is not None else None
    if 'Q' in b:
     a,i,w=training(s,mask)
     train.append((a,i,w,xs[mask],v[mask]))
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(D/'source636.csv'),check_exact=True)
def main():
 gate=[];support=[rec[0] for rec in prepare()]
 for (br,h),t in pd.DataFrame(support).groupby(['branch','h']):
  a=t.active.to_numpy()
  gate.append(dict(branch=br,h=h,wins=a[:-1].sum(),outer=a[-1],passed=int(a[-1] and 4*sum(a[:-1])>=3*(len(a)-1))))
 output('support',support);output('gate',gate);assert all(r['passed'] for r in gate)
 print('PASS')
if __name__=='__main__':main()
