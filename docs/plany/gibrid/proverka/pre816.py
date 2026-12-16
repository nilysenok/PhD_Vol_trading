from run815 import D,P,repo,INPUT,subprocess,load,seal,hashlib,pd,source
from core816 import *
for name,rev in [('K819_krug816','49e7140b7'),('K819_NAMES','7b9cc751e')]:
 card='docs/plany/gibrid/kartochki/'+name+'.md'
 assert (repo/card).read_bytes()==subprocess.check_output(['git','show',rev+':'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}816.csv'
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 if f.exists():assert f.read_bytes()==buf
 else:f.write_bytes(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def digest(x):return hashlib.sha256(x.tobytes(order='C')).hexdigest()

def prepare():
 seal('SYNTH816B.txt');seal('FREEZE815.txt');seal('FREEZE777.txt');seal('FREEZE801.txt')
 assert (D/'TEST816_2.txt').read_text().endswith('OK\n')
 flags=load(D/'gate815.csv');assert len(flags)==18 and flags.passed.all()
 ref=load(D/'files777.csv').set_index('branch')
 keys=['branch','block','h']
 observed=load(D/'blocks815.csv').set_index(keys)
 ledger=pd.read_csv(D/'ledger801.csv',usecols=keys+['rule','days','sha256'],dtype={'block':str}).set_index(keys+['rule'])
 INPUT.clear()
 src=D/'source636.csv'
 assert hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name in (D/'SHA636.txt').read_text()
 for br,year in [('full',2016),('T2019',2018)]:
  axes,seq,raw=source(year,br)
  pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(src).iloc[:len(INPUT)],check_exact=True)
  days=np.concatenate([s for b,s,f in seq])
  p=np.concatenate([np.stack([f[1][:,:,0],*[f[h][:,:,1] for h in H]],axis=-1) for b,s,f in seq]).astype('<f8',order='C')
  assert digest(p)==ref.at[br,'issued'] and len(days)==ref.at[br,'days']
  check=np.array([[base(rv[:i])[0] for i in ds.searchsorted(days)] for ds,rv in axes]).T
  np.testing.assert_allclose(check,p[:,:,0],atol=0,rtol=1.e-9)
  print('B',br,abs(check/p[:,:,0]-1).max(),digest(p))
  if year==2016:prev=raw
  else:pd.testing.assert_frame_equal(prev,raw[raw.date.dt.year<=2016].reset_index(drop=True),check_exact=True)
  old={h:[] for h in H}
  for b,s,f in seq:
   d,y=history20(s,axes)
   for h in H:
    meta=dict(branch=br,block=b,h=h)
    current=f[h]
    np.testing.assert_equal(current[:,:,0],f[1][:,:,0])
    idx=tuple(meta.values())
    B=current[:,:,0];X=current[:,:,1]
    for k,r in enumerate(['B','XP']):
     row=ledger.loc[idx+(r,)]
     assert row.days==len(s) and digest(current[:,:,k].astype('<f8'))==row.sha256
    x,m=features(s,axes,B,X)
    stamp=digest(m)
    assert stamp==observed.at[idx,'sha256']
    for k in [0,-1]:
     trimmed=[(ds[ds<s[k]],rv[ds<s[k]]) for ds,rv in axes]
     a0,b0=features(s[[k]],trimmed,B[[k]],X[[k]])
     np.testing.assert_equal(b0,m[[k]])
     np.testing.assert_allclose(a0,x[[k]],atol=1e-14,rtol=0.)
    ok=m[:,:,1]==2
    y,v,train=label(raw,s,h)
    if old[h]:
     past=tuple(map(np.concatenate,zip(*old[h])))
     ds,i,j,t=past
     assert (ds<t).all() and max(t)<s[0]
     ndays=len(np.unique(ds));names=len(np.unique(i));last=str(max(t))
    else:
     past=None;ndays=names=0;last='';i=np.array([],int);j=np.empty((0,16))
    ct,ids,varied,sizes=layout(i,j)
    warm=ndays>=22 and names==17 and len(ids)>=9 and varied==16 and sizes.min()>0
    ready=int(((y>0)&ok).any(0).sum())
    row=dict(**meta,days=ndays,n=len(i),names=names,last=last,active_names=len(ids),varied=varied,u=sizes[0],p=sizes[1],m=sizes[2],ready=ready,active=int(warm and ready==17),sha256=stamp)
    sel=train&ok
    yield row,meta,axes,s,x,current,y,v,ok,past,ct,ids,warm,sel
    if 'Q' in b:
     a,i=np.nonzero(sel)
     old[h].append((s[a],i,x[sel],v[sel]))
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(src),check_exact=True)
def main():
 gate=[];support=[rec[0] for rec in prepare()]
 for (br,h),t in pd.DataFrame(support).groupby(['branch','h']):
  a=t.active.to_numpy()
  gate.append(dict(branch=br,h=h,wins=a[:-1].sum(),outer=a[-1],passed=int(a[-1] and 4*sum(a[:-1])>=3*(len(a)-1))))
 output('support',support);output('gate',gate)
 print('PASS')
if __name__=='__main__':main()
