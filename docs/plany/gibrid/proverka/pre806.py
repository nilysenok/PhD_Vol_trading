from pre805 import *
from core806 import *
card='docs/plany/gibrid/kartochki/K809_krug806.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','37008a247:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}806.csv'
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 if f.exists():assert f.read_bytes()==buf
 else:f.write_bytes(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def prep():
 seal('SYNTH806.txt');seal('PREFREEZE805.txt');seal('FREEZE804.txt')
 assert (D/'TEST806_0.txt').read_text().endswith('OK\n')
 for row,p,(meta,s,F,axes,y,v,vals) in prepare():
  net=network(vals,row['active'])
  if row['active']:
   np.testing.assert_allclose([center(x[np.isfinite(x)]) for x in vals.T],[x['H'] for x in p],rtol=1.e-12,atol=1.e-12)
  yield row,p,net,(meta,s,F,axes,y,v,vals)
def run():
 L=[];A=[];R=[];Z=[]
 for row,p,net,(meta,*_) in prep():
  L.append(row);A.extend(p)
  for i,ticker in enumerate(NAMES):
   for j,donor in enumerate(NAMES):
    if i==j:continue
    n,a,l,u,c,t=net[i,j]
    Z.append(dict(**meta,ticker=ticker,donor=donor,common=int(n),a=a,minus=l,plus=u,match=c,shift=t))
 for (br,h),g in pd.DataFrame(L).groupby(['branch','h']):
  a=g.active.to_numpy()
  R.append(dict(branch=br,h=h,wins=sum(a[:-1]),outer=int(a[-1]),passed=int(a[-1] and sum(a[:-1])*4>=3*(len(a)-1))))
 assert len(L)==54 and len(A)==918 and len(R)==6 and len(Z)==14688
 for tag,rec in [('support',L),('personal',A),('gate',R),('network',Z)]:
  if tag!='network':assert pd.DataFrame(rec).to_csv(index=False).encode()==(D/f'{tag}805.csv').read_bytes()
  output(tag,rec)
 print('PASS')
if __name__=='__main__':run()
