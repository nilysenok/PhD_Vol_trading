from run777 import D,P,repo,INPUT,subprocess,load,seal,hashlib,pd,source
from core815 import *
card='docs/plany/gibrid/kartochki/K818_krug815.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','85566c0c9:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}815.csv'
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
def run():
 seal('SYNTH815.txt');seal('FREEZE777.txt')
 assert (D/'TEST815_0.txt').read_text().endswith('OK\n')
 ref=load(D/'files777.csv').set_index('branch')
 detail=[];blocks=[];gate=[]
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
  for b,s,f in seq:
   d,y=history20(s,axes)
   for h in H:
    meta=dict(branch=br,block=b,h=h)
    current=f[h]
    np.testing.assert_equal(current[:,:,0],f[1][:,:,0])
    z=matrix(d,y,current[:,:,0],current[:,:,1])
    for k in [0,-1]:
     trimmed=[(ds[ds<s[k]],rv[ds<s[k]]) for ds,rv in axes]
     np.testing.assert_equal(z[[k]],matrix(*history20(s[[k]],trimmed),current[[k],:,0],current[[k],:,1]))
    flags=np.zeros(3,int)
    for i,name in enumerate(NAMES):
     row,passed=stats(z[:,i]);flags+=passed
     detail.append(dict(**meta,ticker=name,**row))
    blocks.append(dict(**meta,days=len(s),sha256=digest(z),**dict(zip('UPM',flags))))
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(src),check_exact=True)
 for (br,h),g in pd.DataFrame(blocks).groupby(['branch','h']):
  for k in 'UPM':
   a=g[k].to_numpy()==17
   gate.append(dict(branch=br,h=h,channel=k,wins=sum(a[:-1]),outer=int(a[-1]),passed=int(a[-1] and sum(a[:-1])*4>=3*(len(a)-1))))
 assert (len(detail),len(blocks),len(gate))==(918,54,18)
 for tag,rec in [('detail',detail),('blocks',blocks),('gate',gate)]:output(tag,rec)
 print('PASS')
if __name__=='__main__':run()
