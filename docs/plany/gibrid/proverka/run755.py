from core755 import *
from pre744 import stream,D,repo,P,seal,load,pd,subprocess,hashlib
card='docs/plany/gibrid/kartochki/K758_krug755.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','393f14b:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}755.csv'
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 if f.exists():assert buf==f.read_bytes()
 else:
  with f.open('xb') as a:a.write(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
 return t
def solve():
 seal('SYNTH755.txt')
 assert (D/'TEST755_0.txt').read_text().endswith('OK\n')
 ref=P/'early_746/support.csv'
 assert hashlib.sha256(ref.read_bytes()).hexdigest()=='eda644d671cd29c809ce7ade9ece9e2750c4145f7facbe9587b507aff73c0ea6'
 xp=load(ref).set_index(['branch','block','h'],verify_integrity=True).active
 assert len(xp)==54
 old=load(D/'support753B.csv').set_index(['branch','block','h','phase'])
 rows=[];gates=[]
 for key,cal,s,cut in stream():
  assert len(cal)==17 and all(len(t) and (np.diff(t)>0).all() for t in cal)
  for h in H:
   i=key['branch'],key['block'],h
   for rec in summary(cal,s,h,cut,int(xp.at[i])):
    for name in ['train','personal','n']:assert rec[name]==old.at[i+('P',),name]
    if rec['shift']==0 and rec['form']=='L':
     assert rec['plus']==sum(old.at[i+(k,),'yesdates'] for k in 'PHN')
    rows.append(dict(**key,**rec))
 x=output('support',rows)
 for (br,h,p),g in x.groupby(['branch','h','form']):
  r=dict(branch=br,h=h,form=p)
  for k,key in [('plain','ready'),('calendar','ready'),('joint','joint')]:
   sub=g[g['shift']==0] if k=='plain' else g
   w=sub.groupby('block',sort=False)[key].min()
   r[k]=w.iloc[:-1].sum()
   r['outer'+k]=w.iloc[-1]
  r['passed']=int(w.iloc[-1] and 4*r['joint']>=3*(len(w)-1))
  gates.append(r)
 output('gate',gates)
 print('PASS')
if __name__=='__main__':solve()
