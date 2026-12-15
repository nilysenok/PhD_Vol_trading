from run778 import make,positions,NAMES,D,P,repo,seal,load,pd,subprocess,hashlib
from core779 import *
card='docs/plany/gibrid/kartochki/K782_krug779.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','fe0b25223:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}779.csv'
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
def stream():
 seal('SYNTH779.txt');seal('FREEZE778.txt')
 assert (D/'TEST779_1.txt').read_text().endswith('OK\n')
 for tag in ['files','blocks','profiles','gate']:
  assert hashlib.sha256((P/f'early_778/{tag}.csv').read_bytes()).hexdigest() in (repo/card).read_text()
 ref=load('blocks778.csv').set_index(['branch','block'])
 f=load('files778.csv').set_index('branch')
 for br,days,axes,r,vec,seq in make():
  assert digest(vec)==f.at[br,'sha256']
  # Preserve true IRAO RV in the outcome mask via the verified original S01.
  from pre728 import source
  _,blocks,raw=source(int(seq[-1][0]),br)
  assert len(seq)==len(blocks)
  for b,s,F0 in seq:
   a,g=positions(days,axes,r,vec,s)
   assert ref.at[(br,b),'sha256']==hashlib.sha256(a.tobytes()+g.tobytes()).hexdigest()
   for j in [0,-1]:
    l=days.searchsorted(s[j])
    if not l:assert not a[j].any() and not g[j].any();continue
    short=[(d[d<s[j]],y[d<s[j]]) for d,y in axes]
    c,e=positions(days[:l],short,r[:l],vec[:l],s[[j]])
    np.testing.assert_equal(c[0],a[j]);np.testing.assert_equal(e[0],g[j])
   for h in H:
    y,v,_=label(raw,s,h)
    m=y>0;target=days.searchsorted(v)
    np.testing.assert_equal(days[target[m]],v[m])
    yield dict(branch=br,block=b,h=h),evaluate(days.searchsorted(s),target,m,y,F0[h][:,:,1],a,g,vec)
def run():
 rows=[];gate=[]
 for tag,arr in stream():
  rows.extend(dict(**tag,**a) for a in report(arr,NAMES))
 t=pd.DataFrame(rows)
 for (br,h,k),group in t.groupby(['branch','h','signal']):
  for r in 'RTC':
   signs=group[group.ticker=='ALL'][r+'_sign'].to_numpy()
   names=group[(group.ticker!='ALL')&(~group.block.str.contains('Q'))][r+'_sign'].to_numpy()
   assert len(names)==17
   outer=signs[-1]
   p=outer if outer and 4*sum(signs[:-1]==outer)>=3*(len(signs)-1) and sum(names==outer)>=9 else 0
   gate.append(dict(branch=br,h=h,signal=k,role=r,pos=sum(signs[:-1]==1),neg=sum(signs[:-1]==-1),outer=outer,npos=sum(names==1),nneg=sum(names==-1),passed=p))
 output('gradient',rows);output('gate',gate);print('PASS')
if __name__=='__main__':run()
