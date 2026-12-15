from run777 import *
from core778 import *
card='docs/plany/gibrid/kartochki/K781_krug778.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','45684e017:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}778.csv'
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
from core592 import axis
def make():
 seal('SYNTH778.txt');seal('FREEZE777.txt')
 assert (D/'TEST778_0.txt').read_text().endswith('OK\n')
 for tag in ['files','clock','support','gate']:assert hashlib.sha256((P/f'early_777/{tag}.csv').read_bytes()).hexdigest() in (repo/card).read_text()
 ref=load('files777.csv').set_index('branch')
 supp=load('support777.csv')
 gate=load('gate777.csv')
 assert gate.passed.sum()==15 and set(gate[gate.passed==0].h)=={22}
 bank=list(history())
 for br,raw,days,seq,p,r,w,keys in bank:
  assert ref.at[br,'issued']==digest(p) and ref.at[br,'receipts']==digest(r)
  for b,s,F0 in seq:
   old=supp[(supp.branch==br)&(supp.block==b)]
   assert len(old)==9 and set(old.sha256)=={digest(w[days.searchsorted(s)])}
 for br,raw,days,seq,p,r,w,keys in bank:
  axes=axis(raw)
  vec=exact(np.array([vector(q) for q in r],dtype=object))
  if br=='full':prev=vec
  else:
   n=days.searchsorted(np.datetime64('2016-01-01'))
   np.testing.assert_equal(prev[:n],vec[:n])
  yield br,days,axes,r,vec,seq
def main():
 files=[];blocks=[];profiles=[];gate=[]
 for br,days,axes,r,vec,seq in make():
  files.append(dict(branch=br,days=len(days),sha256=digest(vec)))
  for b,s,_ in seq:
   tag=dict(branch=br,block=b)
   a,g=positions(days,axes,r,vec,s)
   for j in [0,-1]:
    t=days.searchsorted(s[j])
    if not t:assert not a[j].any() and not g[j].any();continue
    short=[(d[d<s[j]],y[d<s[j]]) for d,y in axes]
    c,e=positions(days[:t],short,r[:t],vec[:t],s[[j]])
    np.testing.assert_equal(c[0],a[j]);np.testing.assert_equal(e[0],g[j])
   block,rows=describe(a,g)
   sha=hashlib.sha256(a.tobytes()+g.tobytes()).hexdigest()
   blocks.append(dict(**tag,**block,sha256=sha))
   profiles.extend(dict(**tag,**e) for e in rows)
   if 'Q' not in b:
    for k in signals:
     n=sum(2*(e['stablepos']+e['stableneg'])>e['active'] for e in rows if e['signal']==k)
     gate.append(dict(branch=br,signal=k,names=n,passed=int(n==17)))
 for tag,t in [('files',files),('blocks',blocks),('profiles',profiles),('gate',gate)]:output(tag,t)
 print('PASS')
if __name__=='__main__':main()
