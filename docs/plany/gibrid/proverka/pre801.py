from core801 import *
from run711 import D,P,repo,INPUT,subprocess,load,seal,hashlib,pd
from pre728 import source
card='docs/plany/gibrid/kartochki/K804_krug801.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','4d59c0572:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}801.csv'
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
 seal('SYNTH801.txt')
 assert (D/'TEST801_0.txt').read_text().endswith('OK\n')
 INPUT.clear();stored=[];prev={};count=0
 for br,year in [('full',2016),('T2019',2018)]:
  axes,seq,raw=source(year,br)
  for b,s,F in seq:
   assert np.all(s[1:]>s[:-1]) and s[-1]<np.datetime64(f'{year+1}-01-01')
   bank=np.stack([F[1][:,:,0]]+[F[h][:,:,1] for h in H],axis=2)
   if b.startswith('2015'):
    if b in prev:
     d0,v0=prev[b];np.testing.assert_equal(s,d0);np.testing.assert_equal(bank,v0)
    else:prev[b]=(s,bank)
   for h in H:
    assert np.isfinite(F[h]).all() and (F[h]>0).all()
    np.testing.assert_equal(F[h][:,:,0],bank[:,:,0])
    count+=5
    for full,small in zip(action(bank,h),action(bank[:1].copy(),h)):np.testing.assert_equal(full[0],small[0])
    for full,small in zip(action(bank,h),action(bank[-1:].copy(),h)):np.testing.assert_equal(full[-1],small[0])
    stored.append((dict(branch=br,block=b,h=h),bank,s,F[h],axes,raw))
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(D/'source636.csv'),check_exact=True)
 assert count==270 and len(prev)==4
 print('PASS archive',count)
 return stored
def run():
 supp=[];gate=[]
 for meta,bank,*_ in archive():
  supp.extend(dict(**meta,**q) for q in coverage(bank,meta['h']))
 for (br,h,k),t in pd.DataFrame(supp).groupby(['branch','h','signal']):
  a=t.active.to_numpy()
  gate.append(dict(branch=br,h=h,signal=k,wins=a[:-1].sum(),outer=a[-1],passed=int(a[-1] and 4*sum(a[:-1])>=3*(len(a)-1))))
 assert len(supp)==270 and len(gate)==30
 output('support',supp);output('gate',gate)
 print('PASS')
if __name__=='__main__':run()
