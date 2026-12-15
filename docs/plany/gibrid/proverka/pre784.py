from run777 import D,P,repo,seal,load,pd,subprocess,hashlib,history,digest
from core592 import axis
from core783 import *
card='docs/plany/gibrid/kartochki/K787_krug784.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','5a0bce380:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}784.csv'
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 assert buf==(D/f"{tag}783.csv").read_bytes() if tag in ["support","gate"] else True
 if f.exists():assert f.read_bytes()==buf
 else:f.write_bytes(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def prepare():
 seal("SYNTH784.txt");seal("PREFREEZE783.txt");seal('FREEZE780.txt');seal('FREEZE777.txt')
 assert (D/'TEST784_0.txt').read_text().endswith('OK\n')
 ref=load('clock780.csv').set_index(['branch','block','h']).sort_index()
 saved=load('files777.csv').set_index('branch')
 for br,raw,days,seq,p,r,w,keys in history():
  assert digest(p)==saved.at[br,'issued'] and digest(r)==saved.at[br,'receipts']
  axes=axis(raw)
  Y=np.full((len(days),17),np.nan)
  for i,(d,y) in enumerate(axes):
   keep=d>=days[0]
   Y[days.searchsorted(d[keep]),i]=y[keep]
  bank={h:receipts(days,axes,p[:,:,j],h) for j,h in enumerate(H,1)}
  for h,arr in bank.items():assert set(ref.loc[br].xs(h,level='h').sha256)=={digest(arr)}
  old={h:[] for h in H}
  for b,s,F0 in seq:
   ix=days.searchsorted(s)
   for j,h in enumerate(H,1):
    tag=dict(branch=br,block=b,h=h)
    x=np.stack([window(k,Y,p,j) for k in ix])
    for u in [0,-1]:
     l=ix[u];np.testing.assert_equal(x[u],window(l,Y[:l],p[:l+1],j))
    y,v,m=label(raw,s,h)
    good=(x[:,:,0]==1)
    assert (good==good[:,:1]).all()
    a=carriers(bank[h],ix,h)[0]
    assert len(a)==ref.at[(br,b,h),'A']
    keep=m.all(1)&(days.searchsorted(v)==(ix+h)[:,None]).all(1)
    np.testing.assert_equal(a,ix[keep]+h)
    keep&=good[:,0]
    info=graph(old[h],h)[0]
    ready=int((good&(y>0)).any(0).sum())
    row=dict(**tag,**info,ready=ready,active=int(warm(info) and ready==17),sha256=digest(x))
    yield row,tag,axes,s,x,F0[h],y,v,old[h],keep,bank[h][ix[keep]+h,:,1]
    if 'Q' in b:old[h].append((ix[keep],x[keep,:,1:]))
def main():
 gate=[];support=[rec[0] for rec in prepare()]
 for (br,h),t in pd.DataFrame(support).groupby(['branch','h']):
  a=t.active.to_numpy()
  gate.append(dict(branch=br,h=h,wins=a[:-1].sum(),outer=a[-1],passed=int(a[-1] and 4*sum(a[:-1])>=3*(len(a)-1))))
 output('support',support);output('gate',gate);assert all(r['passed'] for r in gate)
 print('PASS')
if __name__=='__main__':main()
