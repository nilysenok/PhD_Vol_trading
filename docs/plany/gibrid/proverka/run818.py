from pre816 import *
from core818 import *
import sys
card='docs/plany/gibrid/kartochki/K821_krug818.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','47af79eb8:'+card],cwd=D)
keys=['branch','block','h']
def archive():
 seal('SYNTH818.txt')
 assert (D/'TEST818_0.txt').read_text().endswith('OK\n')
 ref=D/'SHA816.txt'
 assert hashlib.sha256(ref.read_bytes()).hexdigest()=='d08890cfa74168ee3f72b0fabd2bcfca9cdd55fde53f130e0b4ed9213228d1ef'
 def verify(name):
  p=P/'early_816'/name
  assert hashlib.sha256(p.read_bytes()).hexdigest()+'  ../early_816/'+name in ref.read_text().splitlines()
  return load(p) if name.endswith('.csv') else p.read_text()
 ledger,support,params,switch,gate,storage=[verify(n) for n in ('ledger.csv','support.csv','params.csv','switches.csv','gate.csv','storage.txt')]
 assert len(gate)==6 and gate.passed.all()
 with (D/f'STREAM818_{sys.argv[1]}.txt').open('xb') as f:
  result=subprocess.run(['python3','-W','error','-m','models_v2.gl3v.gibrid.screen816','--release','--check','--stream'],cwd=repo,stdout=subprocess.PIPE,stderr=f,check=True)
 buf=result.stdout
 sha=hashlib.sha256(buf).hexdigest()
 assert len(buf)==22794960 and sha=='c55e1c463fcb2be9cefbe7d5a7acf9b25949281b041de0e05d63ec7dcc0027e3' and sha in storage
 pos=0;bank={}
 for t in ledger.itertuples():
  k=(t.branch,t.block,t.h,t.rule)
  a=np.frombuffer(buf,dtype='<f8',count=t.days*17,offset=pos).reshape(-1,17)
  assert digest(a)==t.sha256 and k not in bank
  bank[k]=a;pos+=a.nbytes
 assert pos==len(buf) and len(bank)==1998
 print('PASS archive',len(bank),pos,sha)
 return bank,support.fillna('').set_index(keys),params.set_index(keys+['rule','ticker']),switch.set_index(keys+['rule'])
def run():
 bank,support,_,_=archive()
 personal=[];panel=[];hist={};gate=[]
 for row,meta,axes,s,f,anchors,y,v,ok,past,ct,ids,warm,sel in prepare():
  key=tuple(meta.values())
  assert support.loc[key].to_dict()=={k:r for k,r in row.items() if k not in meta}
  X=bank[key+('XP',)];T=bank[key+('T0',)]
  np.testing.assert_equal(bank[key+('B',)],anchors[:,:,0]);np.testing.assert_equal(X,anchors[:,:,1])
  if meta['block']=='2015Q1':np.testing.assert_equal(T,X)
  prior=hist.setdefault((meta['branch'],meta['h']),[])
  if prior:
   y0,x0,t0=map(np.concatenate,zip(*prior))
   _,i,feat,d=past
   assert len(i)==len(y0)==row['n']
   p,o=calc(i,d,y0,x0,t0,feat[:,14],row['active'])
  else:
   e=np.array([],int);p,o=calc(e,e,e,e,e,e,False)
  assert o['n']==row['n']
  panel.append(dict(**meta,**{k:row[k] for k in ['days','last','ready','active']},**o))
  personal.extend(dict(**meta,ticker=name,**q) for name,q in zip(NAMES,p))
  if 'Q' in meta['block']:prior.append((y[sel],X[sel],T[sel]))
 for (br,h),t in pd.DataFrame(panel).groupby(['branch','h']):
  for name in 'QRS':
   wins=t[name].iloc[:-1].sum();outer=t[name].iloc[-1]
   gate.append(dict(branch=br,h=h,channel=name,wins=wins,outer=outer,passed=int(outer and 4*wins>=3*(len(t)-1))))
 print(pd.DataFrame(gate).to_string(index=False))
 assert (len(personal),len(panel),len(gate))==(918,54,18)
 for name,rows in [('personal',personal),('support',panel),('gate',gate)]:
  p=D/f'{name}818.csv';data=pd.DataFrame(rows).to_csv(index=False).encode()
  if p.exists():assert p.read_bytes()==data
  else:p.write_bytes(data)
  print(name,len(rows),hashlib.sha256(data).hexdigest())
 print('PASS')
if __name__=='__main__':run()
