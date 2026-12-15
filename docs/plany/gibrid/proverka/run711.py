from core711 import *
from run592 import D,repo,P,INPUT,read,axis,subprocess
card='docs/plany/gibrid/kartochki/K714_krug711.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','44213d8ae:'+card],cwd=D)
def load(path):return pd.read_csv(path,dtype={'block':str},float_precision='round_trip')
def seal(name):subprocess.run(['shasum','-a','256','-c',name],cwd=D,check=True)
if __name__=='__main__':
 seal('SYNTH711.txt');assert '\nOK\n' in (D/'TEST711_0.txt').read_text()
 runs=[]
 for b,y in [('full',2016),('T2019',2018)]:
  raw=read(y)
  if runs:pd.testing.assert_frame_equal(prev,raw[raw.date.dt.year<=2016].reset_index(drop=True),check_exact=True)
  prev=raw;runs.append(sample(axis(raw),y,b))
 src=D/'source636.csv'
 assert hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name in (D/'SHA636.txt').read_text()
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(src),check_exact=True)
 for tag in runs[0]:
  x=pd.DataFrame(runs[0][tag]+runs[1][tag]);print(tag,len(x))
  if tag=='gate':print(x.to_string(index=False))
  x.to_csv(D/(tag+'711.csv'),index=False,mode='x')
 print('PASS')
