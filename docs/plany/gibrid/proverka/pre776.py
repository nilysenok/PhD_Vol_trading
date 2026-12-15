from run775 import D,P,repo,INPUT,subprocess,load,seal,hashlib,pd,stream
from core776 import *
card='docs/plany/gibrid/kartochki/K779_krug776.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','f1be4e4ae:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}776.csv'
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
 for tag in ['SYNTH776','FREEZE775']:seal(tag+'.txt')
 assert (D/'TEST776_0.txt').read_text().endswith('OK\n')
 for name in ['geometry','gate','support','counts']:
  assert hashlib.sha256((P/f'early_775/{name}.csv').read_bytes()).hexdigest() in (repo/card).read_text()
 t=load(D/'gate775.csv')
 assert len(t)==18 and t.passed.all() and t.fpassed.sum()==6 and t[t.signal=='b'].fpassed.all()
 prev=load(D/'support775.csv').set_index(['branch','block','h','signal'])
 past={}
 for tag,ref,sha,s,z,a,hs,F in stream():
  br,b=tag.values()
  for h in H:
   y,v,m=label(a,s,h)
   tr=past.setdefault((br,h),[])
   u=ready(tr,s[0])
   for k in 'abc':
    t=prev.loc[br,b,h,k]
    assert t.sha256==sha and (u['days'],u['n'],u['names'])==(t.days,t.n,t.names)
    assert not t.n or u['last']==t['last']
   meta=dict(**tag,h=h)
   yield dict(**meta,**u),meta,s,z,a,hs,F[h],y,v,m
   if 'Q' in b:
    j,i=np.where(m);tr.append((s[j],i,v[m],z[m,0]==1,z[m,52:55]))
def main():
 gate=[];support=[rec[0] for rec in prepare()]
 for (br,h),t in pd.DataFrame(support).groupby(['branch','h']):
  a=t.active.to_numpy()
  gate.append(dict(branch=br,h=h,wins=a[:-1].sum(),outer=a[-1],passed=int(a[-1] and 4*sum(a[:-1])>=3*(len(a)-1))))
 output('support',support);output('gate',gate);assert all(r['passed'] for r in gate)
 print('PASS')
if __name__=='__main__':main()
