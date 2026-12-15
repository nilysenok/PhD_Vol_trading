from pre791 import *
from core794 import *
card='docs/plany/gibrid/kartochki/K797_krug794.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','139895cc2:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}794.csv'
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 if f.exists():assert f.read_bytes()==buf
 else:f.write_bytes(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def verify():
 seal('SYNTH794.txt');seal('PREFREEZE791.txt')
 assert (D/'TEST794_0.txt').read_text().endswith('OK\n')
def main():
 verify()
 gate=[];support=[rec[0] for rec in prepare()]
 for (br,h),t in pd.DataFrame(support).groupby(['branch','h']):
  a=t.active.to_numpy()
  gate.append(dict(branch=br,h=h,wins=a[:-1].sum(),outer=a[-1],passed=int(a[-1] and 4*sum(a[:-1])>=3*(len(a)-1))))
 output('support',support);output('gate',gate);assert all(r['passed'] for r in gate)
 for tag in ["support","gate"]:assert (D/f"{tag}791.csv").read_bytes()==(D/f"{tag}794.csv").read_bytes()
 print('PASS')
if __name__=='__main__':main()
