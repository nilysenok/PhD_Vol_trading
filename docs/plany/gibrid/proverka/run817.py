from pre816 import *
from core817 import *
import sys
card='docs/plany/gibrid/kartochki/K820_krug817.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','f03144d14:'+card],cwd=D)
keys=['branch','block','h']
def archive():
 seal('SYNTH817.txt')
 assert (D/'TEST817_1.txt').read_text().endswith('OK\n')
 ref=D/'SHA816.txt'
 assert hashlib.sha256(ref.read_bytes()).hexdigest()=='d08890cfa74168ee3f72b0fabd2bcfca9cdd55fde53f130e0b4ed9213228d1ef'
 def verify(name):
  p=P/'early_816'/name
  assert hashlib.sha256(p.read_bytes()).hexdigest()+'  ../early_816/'+name in ref.read_text().splitlines()
  return load(p) if name.endswith('.csv') else p.read_text()
 ledger,support,params,switch,gate,storage=[verify(n) for n in ('ledger.csv','support.csv','params.csv','switches.csv','gate.csv','storage.txt')]
 assert len(gate)==6 and gate.passed.all()
 with (D/f'STREAM817_{sys.argv[1]}.txt').open('xb') as f:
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
 bank,support,params,sw=archive()
 personal=[];panel=[];hist={}
 for row,meta,axes,s,f,anchors,y,v,ok,past,ct,ids,warm,sel in prepare():
  key=tuple(meta.values())
  assert support.loc[key].to_dict()=={k:r for k,r in row.items() if k not in meta}
  def get(rule):return bank[key+(rule,)]
  B=get('B');X=get('XP')
  np.testing.assert_equal(B,anchors[:,:,0]);np.testing.assert_equal(X,anchors[:,:,1])
  for idx,(code,parent) in enumerate(parents.items()):
   rule=code+'_J';F=get(parent)
   old=hist.setdefault((meta['branch'],meta['h'],code),[])
   if 'Q' in meta['block']:
    old.append(y[sel]/F[sel]);continue
   assert len(ids)==17 and warm
   rho=np.concatenate(old)
   assert len(rho)==row['n']
   gs=np.array([params.at[key+(rule,name),'slope'] for name in NAMES])
   tag=dict(**meta,rule=rule)
   records=[];hds=[];fresh=[]
   for i,name in enumerate(NAMES):
    take=past[1]==i;raw=past[2][take];days=past[3][take]
    assert len(raw)==params.at[key+(rule,name),'rows']==len(np.unique(days))
    means=raw.mean(0);t=raw-means
    j=10+2*idx
    z=t[:,list(range(length[parent]))+[j+1]]
    vals,h,qe=curvature(t[:,j],z,rho[take],gs[i],gs.mean())
    hds.append(pd.Series(h,index=days));fresh.append(qe)
    Q=get(rule)[:,i]
    b=np.log1p((Q-F[:,i])/F[:,i])
    np.testing.assert_allclose(b,np.where(ok[:,i],gs[i]*(f[:,i,j]-means[j]),0.),atol=1.e-11,rtol=0.)
    c=crossing(B[:,i],X[:,i],F[:,i],Q,y[:,i],get('Z'+parent)[:,i],get('Z'+rule)[:,i])
    record=dict(**vals,**c)
    personal.append(dict(**tag,ticker=name,**record));records.append(record)
   table=pd.DataFrame(records)
   names='rows H0 H1 direction total n equal tie still away toward hit toB toX gainB gainX positive harm'.split()
   out={k:table[k].sum() for k in names}
   out['first']=min((v0 for v0 in table['first'] if v0>0),default=0.)
   out['eff'],out['share']=concentration(pd.concat(hds).groupby(level=0).sum().to_numpy())
   out['fresh']=fsum(fresh)/out['H0'] if out['H0'] else 0.
   for k in ['shrink0','shrink1']:out[k]=table[k].median()
   out.update(S=int(out['shrink0']>.5),A=int(out['fresh']<=.5),D=int(out['toward']>0 and out['toX']+out['toB']==0))
   recorded=sw.loc[key+('Z'+rule,)]
   for k in ['toB','toX']:assert recorded[k]==out[k]
   for k in ['gainB','gainX']:assert abs(recorded[k]-out[k])<1e-13
   assert abs(out['positive']-out['harm']-out['gainB']-out['gainX'])<1e-13
   panel.append(dict(**tag,**out))
 assert (len(personal),len(panel))==(306,18)
 for name,rows in [('personal',personal),('panel',panel)]:
  p=D/f'{name}817.csv';data=pd.DataFrame(rows).to_csv(index=False).encode()
  if p.exists():assert p.read_bytes()==data
  else:p.write_bytes(data)
  print(name,len(rows),hashlib.sha256(data).hexdigest())
 print('PASS')
if __name__=='__main__':run()
