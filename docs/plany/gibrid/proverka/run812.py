from run811 import *
from core812 import *
card='docs/plany/gibrid/kartochki/K815_krug812.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','16c138084:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}812.csv'
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 if f.exists():assert f.read_bytes()==buf
 else:f.write_bytes(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())

def run():
 seal('SYNTH812.txt');seal('FREEZE811.txt')
 assert (D/'TEST812_0.txt').read_text().endswith('OK\n')
 ref=load(D/'blocks811.csv').set_index(['branch','block'])
 detail=[];blocks=[];gate=[]
 for meta,s,z in history():
  line=ref.loc[tuple(meta.values())]
  assert line.days==len(s) and hashlib.sha256(z.tobytes()).hexdigest()==line.sha256
  m=transform(z)
  assert m.shape==(len(s),17,3,17)
  np.testing.assert_equal(m[[0,-1]],transform(z[[0,-1]]))
  hits=np.zeros(3,int)
  for i,name in enumerate(NAMES):
   ok=np.ones(3,bool)
   for k in range(3):
    vals,passed=count(m[:,i,k])
    ok&=passed
    detail.append(dict(**meta,ticker=name,phase=k,**vals))
   hits+=ok
  blocks.append(dict(**meta,days=len(s),sha256=hashlib.sha256(m.tobytes()).hexdigest(),**dict(zip('ALC',hits))))
 for br,g in pd.DataFrame(blocks).groupby('branch'):
  for k in 'ALC':
   a=g[k].to_numpy()==17
   gate.append(dict(branch=br,channel=k,wins=sum(a[:-1]),outer=int(a[-1]),passed=int(a[-1] and sum(a[:-1])*4>=3*(len(a)-1))))
 assert (len(detail),len(blocks),len(gate))==(918,18,6)
 for tag,rec in [('detail',detail),('blocks',blocks),('gate',gate)]:output(tag,rec)
 print('PASS')
if __name__=='__main__':run()
