from core752 import *
from run711 import D,P,repo,read,INPUT,subprocess,load,seal,hashlib,pd
card='docs/plany/gibrid/kartochki/K755_krug752.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','0af9a374d:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}752.csv'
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
from pre728 import source
def digest(a):return hashlib.sha256(a.astype('<f8',copy=False).tobytes()).hexdigest()
from core746 import label
from release743 import generate
import sys
verified='e8684a4978dbc04b02a1f80c31035957be35899eceb1a8ed753bf6d73d4cfa33'
def probabilities(token):
 seal('FREEZE743.txt')
 keycols=['branch','block','h','base','rule']
 fields=keycols+['requests','sha256']
 def ledger(p):return pd.read_csv(p,dtype={'block':str},usecols=fields)
 own=ledger(D/'ledger743.csv')
 old=ledger(P/'early_743/ledger.csv')
 assert len(own)==756 and own[keycols].equals(old[keycols])
 with (D/f'STREAM743in752_{token}.txt').open('xb') as log:
  res=subprocess.run(['python3','-W','error','-m','models_v2.gl3v.gibrid.screen743','--check','--release','--stream'],cwd=repo,stdout=subprocess.PIPE,stderr=log)
 assert res.returncode==0 and hashlib.sha256(res.stdout).hexdigest()==verified
 offset=0;worst=0.;peak=0.;bank={}
 for j,(meta,row,f,*_) in enumerate(generate()):
  assert digest(f)==own.sha256[j] and meta==own.loc[j,keycols].to_dict()
  a=np.frombuffer(res.stdout,dtype='<f8',count=f.size,offset=offset).reshape(f.shape)
  assert digest(a)==old.sha256[j] and a.size==2*old.requests[j]
  offset+=f.nbytes
  diff=abs(a-f)
  ref=np.minimum(abs(a),abs(f))
  rel=np.divide(diff,ref,out=np.zeros_like(diff),where=ref!=0)
  assert not np.any((ref==0)&(diff!=0))
  worst=max(worst,diff.max());peak=max(peak,rel.max())
  bank[tuple(meta[k] for k in keycols)]=a[:,:,1]
 print('K746',len(bank),offset,verified,worst,peak,flush=True)
 assert len(bank)==756 and offset==len(res.stdout) and worst<=1.e-11 and peak<=1.e-11
 return bank
def stream():
 seal('SYNTH751B.txt');seal('SYNTH751.txt');seal('FREEZE750.txt');seal('ORDERFREEZE750.txt');seal('FREEZE742.txt')
 assert '\nOK\n' in (D/'TEST751_0.txt').read_text()
 ref=load(D/'signatures_order750.csv').set_index(['branch','block','h','base'])
 rawref=load(D/'signatures750.csv').set_index(['branch','block','h','base'])
 markets=load(D/'market750.csv').set_index(['branch','block'])
 masks=load(D/'masks742.csv').set_index(['branch','block'])
 INPUT.clear()
 for br,year in [('full',2016),('T2019',2018)]:
  ax,seq,raw=source(year,br)
  year0=np.unique(raw[raw.date.dt.year==2014].date.to_numpy(dtype='datetime64[D]'))
  hist={(h,k):[[] for _ in NAMES] for h in H for k in 'RO'}
  for b,s,F in [('2014',year0,None),*seq]:
   cut=np.datetime64(pd.Period(b).start_time,'D')
   mat=morning(ax,s);daily=market(mat)
   assert hashlib.sha256(mat.tobytes()).hexdigest()==masks.at[(br,b),'sha256']
   assert hashlib.sha256(daily.tobytes()).hexdigest()==markets.at[(br,b),'sha256']
   for h in H:
    meta=dict(branch=br,block=b,h=h)
    if F is not None:
     cfg={}
     for code,k in zip('RO',[1,0]):
      old=hist[h,code]
      tags=np.stack([tally(r,mat[:,i,k],daily[:,2],cut) for i,r in enumerate(old)],1)
      assert hashlib.sha256(tags.tobytes()).hexdigest()==rawref.at[(br,b,h,code),'sha256']
      assert hashlib.sha256(tags[:,:,[0,1,2,3,4,5,6,8,7,9,10]].tobytes()).hexdigest()==ref.at[(br,b,h,code),'sha256']
      cfg[code]=old,mat[:,:,k],daily[:,2],tags
     yield meta,s,F[h],cfg,ax,raw
    if str(year)!=b:
     _,t,i,v,a,q=paths(ax,s,h,mat,raw)
     for j,n,end,row,qty in zip(s.searchsorted(t),i,v,a,q[:,-1]):
      m=daily[j,2]
      if m>0:
       for code,k in zip('RO',[1,0]):hist[h,code][n].append((end,int(qty),int(row[k]),int(m)))
 src=D/'source636.csv'
 assert hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name in (D/'SHA636.txt').read_text()
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(src),check_exact=True)
def inputs(token):
 seal('SYNTH752.txt')
 assert (D/'TEST752_0.txt').read_text().endswith('OK\n')
 fields=['branch','block','h','rule','sha256']
 def ledger(p):return pd.read_csv(p,dtype={'block':str},usecols=fields)
 own=ledger(D/'ledger751.csv')
 assert len(own)==2862 and own.equals(ledger(P/'early_751/ledger.csv'))
 sig=own.set_index(fields[:-1]).sha256
 pr=probabilities(token)
 checked=0;sha=hashlib.sha256()
 for meta,s,F,cfg,axes,raw in stream():
  br,b,h=meta.values();crosses=[];new=[];supp=[]
  for code,(old,d,m,tags) in cfg.items():
   details=[summarize(tags[:,idx],(d[:,idx]>0)&(m>0)) for idx in range(17)]
   z=combine(details)
   a=min(row['l5'] for row in details)
   dif={k:z[k+'_days'] for k in ('AD','AM','DM')}
   supp.append(dict(**meta,base=code,minimum=a,**dif))
   p=pr[br,b,h,code,'U']
   delta=np.stack([pr[br,b,h,code,key]-p for key in models],axis=2)
   factors=[];bad=0;neg=np.zeros(6,int)
   for i,rec in enumerate(old):
    u,e,x=cross(rec,d[:,i],m,tags[:,i],p[:,i],delta[:,i,:])
    factors.append(u);neg+=e;bad+=x
   crosses.append(dict(**meta,base=code,active=z['l5'],refused=bad,**dict(zip(laws[1:],neg))))
   assert bad==0,crosses
   new.append(np.stack(factors,axis=1)*F[:,:,1,None])
  f=np.concatenate([F,*new],axis=2)
  assert f.shape==(len(s),17,93) and np.isfinite(f).all() and (f>0).all()
  for j,r in enumerate(rules):
   a=f[:,:,j];sha.update(a.astype('<f8',copy=False).tobytes())
   if r in archive_rules:
    assert digest(a)==sig[br,b,h,r],(meta,r)
    checked+=1
  y,v,_=label(raw,s,h)
  personal=(y>0).sum(0).min()
  for row in supp:
   row.update(personal=personal,active=int(min(personal,row['minimum'],row['AD'],row['AM'],row['DM'])>0))
  yield meta,s,axes,f,y,v,crosses,supp
 assert checked==2862
 print('K754',checked,'K755',sha.hexdigest())
def run():
 supp=[];gate=[];records=[]
 for meta,s,axes,f,y,v,c,r in inputs(sys.argv[1]):
  records.extend(c);supp.extend(r)
 for (br,h,c),q in pd.DataFrame(supp).groupby(['branch','h','base']):
  k=q.active.iloc[:-1].sum()
  out=q.active.iloc[-1]
  gate.append(dict(branch=br,h=h,base=c,wins=k,outer=out,passed=int(k*4>=3*(len(q)-1) and out)))
 for tag,rec in [('support',supp),('gate',gate),('cross',records)]:
  output(tag,rec)
  if tag!='cross':assert (D/f'{tag}752.csv').read_bytes()==(D/f'{tag}751.csv').read_bytes()
 print(pd.DataFrame(records).sum(numeric_only=True))
 print('PASS' if min(t['passed'] for t in gate) else 'STOP')
if __name__=='__main__':run()
