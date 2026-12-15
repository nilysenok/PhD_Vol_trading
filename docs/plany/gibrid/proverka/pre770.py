from run769 import D,P,repo,INPUT,subprocess,load,seal,hashlib,put,inputs,markets,check_trim,stream
from core770 import *
card='docs/plany/gibrid/kartochki/K773_krug770.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','5cd60bd18:'+card],cwd=D)
def output(tag,rec):
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 put(D/f'{tag}770.csv',buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def main():
 seal('SYNTH770.txt');seal('FREEZE769.txt')
 assert (D/'TEST770_0.txt').read_text().endswith('OK\n')
 assert (D/'AUDIT769_0.txt').read_text().endswith('PASS\n')
 support=[];personal=[];gate=[]
 for st,r in stream():support.append(st);personal.extend(r)
 for (br,h),t in pd.DataFrame(support).groupby(['branch','h']):
  a=t.active.to_numpy()
  gate.append(dict(branch=br,h=h,wins=a[:-1].sum(),outer=a[-1],passed=int(a[-1] and 4*sum(a[:-1])>=3*(len(a)-1))))
 for tag,x in [('personal',personal),('support',support),('gate',gate)]:
  assert pd.DataFrame(x).to_csv(index=False).encode()==(D/f'{tag}769.csv').read_bytes()
  if tag!='personal':output(tag,x)
 assert all(r['passed'] for r in gate)
 print('PASS')
if __name__=='__main__':main()
