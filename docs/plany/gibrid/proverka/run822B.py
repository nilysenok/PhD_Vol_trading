from pre816 import *
from core821 import *
from core822 import *
import sys
card='docs/plany/gibrid/kartochki/K825_krug822.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','da5033de1:'+card],cwd=D)
keys=['branch','block','h']
def archive():
 seal('SYNTH822B.txt')
 assert (D/'TEST822_1.txt').read_text().endswith('OK\n')
 ref=D/'SHA821.txt'
 assert hashlib.sha256(ref.read_bytes()).hexdigest()=='fa5ba13edc695c402014e57235c37ccb14249f7c4de041d636b3ba7b3c0b7fa3'
 def verify(name):
  p=P/'early_821'/name
  assert hashlib.sha256(p.read_bytes()).hexdigest()+'  ../early_821/'+name in ref.read_text().splitlines()
  return load(p) if name.endswith('.csv') else p.read_text()
 ledger,support,history,gate,storage=[verify(n) for n in ('ledger.csv','support.csv','history.csv','gate.csv','storage.txt')]
 assert len(gate)==6 and gate.passed.all()
 with (D/f'STREAM822_{sys.argv[1]}.txt').open('xb') as f:
  result=subprocess.run(['python3','-W','error','-m','models_v2.gl3v.gibrid.screen821','--release','--check','--stream'],cwd=repo,stdout=subprocess.PIPE,stderr=f,check=True)
 buf=result.stdout
 sha=hashlib.sha256(buf).hexdigest()
 assert len(buf)==6160800 and sha=='a1d9f22aaa5aeab80c97f8f8ad25e0cb91df79b427c2c4c8df3b920f24ee210e' and sha in storage
 pos=0;bank={}
 for t in ledger.itertuples():
  k=(t.branch,t.block,t.h,t.rule)
  a=np.frombuffer(buf,dtype='<f8',count=t.days*17,offset=pos).reshape(-1,17)
  assert digest(a)==t.sha256 and k not in bank
  bank[k]=a;pos+=a.nbytes
 assert pos==len(buf) and len(bank)==540
 print('PASS archive',len(bank),pos,sha)
 return bank,verify('decision.csv'),support.fillna('').set_index(keys),ledger.set_index(keys+['rule']),verify('groups.csv').set_index(keys+['rule','axis','key'])
def output(tag,rec):
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 f=D/f'{tag}822.csv'
 if f.exists():assert f.read_bytes()==buf
 else:f.write_bytes(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def pre():
 seal('PREFREEZE821.txt');seal('FREEZE821.txt')
 bank,decision,support,ledger,groups=archive()
 pd.testing.assert_frame_equal(decision.sort_values(['branch','h','rule']).reset_index(drop=True),load(D/'decision821.csv').sort_values(['branch','h','rule']).reset_index(drop=True),check_exact=True)
 own=load(D/'ledger821.csv').set_index(keys+['rule'])
 pd.testing.assert_frame_equal(support.sort_index(),load(D/'support821.csv').fillna('').set_index(keys).sort_index(),check_like=True,check_exact=True)
 own0=load(D/'ledger821.csv').set_index(keys+['rule'])
 recorded={}
 archived=[]
 nmonth=0
 for old,meta,axes,s,f,anchors,y,v,ok,past,ct,ids,warm,sel in prepare():
  key=tuple(meta.values())
  if key[2]==1:
   _,stamp=matrix25(s,axes)
   for k in (0,-1):
    sub=[(d[d<s[k]],q[d<s[k]]) for d,q in axes]
    _,mm=matrix25(s[[k]],sub)
    np.testing.assert_equal(mm,stamp[[k]])
   live=ok&(stamp[:,:,29]>=0)
   mask=np.full((len(s),17,31),-1,dtype='<i8')
   mask[:,:,:30]=stamp;mask[:,:,30]=np.where(stamp[:,:,29]>=0,live,-1)
   sha=digest(mask)
  assert support.at[key,'sha256']==sha
  ev=y>0;w=1/(17*ev.sum(0));months=s.astype('datetime64[M]').astype(str)
  rules=['B','XP','T0','C_J','L_J',*methods]
  a={r:bank[key+(r,)] for r in rules}
  np.testing.assert_equal(a['B'],anchors[:,:,0]);np.testing.assert_equal(a['XP'],anchors[:,:,1])
  baseline=None
  for r,q in a.items():
   row=ledger.loc[key+(r,)]
   if r in rules[:5]:assert row.sha256==own0.at[key+(r,),'sha256']
   if '2015' in key[1]:
    token=key[1:]+(r,)
    assert recorded.setdefault(token,row.sha256)==row.sha256
   assert row.days==len(s) and row.n==ev.sum()
   u=np.where(ev,y/q,1.)
   loss=(u-1-np.log(u))*w
   if baseline is None:baseline=loss
   assert abs(fsum(loss.flat)-row.loss)<1.e-12 and abs(row.loss-own.at[key+(r,),'loss'])<1.e-12
   if 'Q' not in key[1]:
    for month in np.unique(months):
     take=(months[:,None]==month)&ev
     if take.any():
      item=groups.loc[key+(r,'month',month)]
      assert take.sum()==item.n and abs(fsum((loss-baseline)[take])-item.dq)<1.e-12
      nmonth+=1
  archived.append((meta,a,y,v,support.at[key,'active']))
 assert len(archived)==54 and len(decision)==18 and nmonth==sum(groups.index.get_level_values('axis')=='month')
 print('pre PASS',nmonth,flush=True)
 return archived,ledger
def run():
 blocks,ledger=pre()
 dailyrows=[];years=[];total=[];inf=[];checks={}
 fields=['S','J','H','N','A','perm']
 for meta,a,y,v,active in blocks:
  br,block,h=meta.values();annual='Q' not in block
  for parent,rules in [('L_J',methods),('D','PMR')]:
   for rule in rules:
    tag=dict(**meta,base=parent,rule=rule)
    dates,c,r,b=align(y,v,a[parent],a[rule]);values=day(c,r,b)
    summary=dict(**tag,n=sum(values['m']),dates=len(dates))
    for k in ['perm','H','N']:summary[k]=fsum(values[k])
    for k in 'SJA':
     for name,z in zip(['mass','up','down','one','span'],stats(values[k])):summary[k+name]=z
    assert abs(summary['Smass']-ledger.at[(br,block,h,parent),'loss']+ledger.at[(br,block,h,rule),'loss'])<1.e-12
    total.append(summary)
    one=bool(active and min(summary[k+'one'] for k in 'SJA')>1.e-12)
    span=bool(active and len(dates)>=27 and min(summary[k+'span'] for k in 'SJA')>1.e-12)
    checks.setdefault((br,h,parent,rule),[]).append((one,span))
    if not annual:continue
    for j,d in enumerate(dates):
     dailyrows.append(dict(**tag,date=str(d),**{k:z[j] for k,z in values.items()}))
    months=dates.astype('datetime64[M]').astype(str)
    for m in np.unique(months):years.append(dict(**tag,month=m,**{k:fsum(values[k][months==m]) for k in fields}))
    robust=True
    for j,nm in enumerate(NAMES):
     wt=c.copy();wt[:,j]=0
     tmp={k:fsum(z) for k,z in day(wt,r,b,False).items()}
     robust&=min(tmp[k] for k in 'SJA')>1e-12
     inf.append(dict(**tag,ticker=nm,**tmp))
    checks[(br,h,parent,rule)].append(robust)
 gates=[]
 for (br,h,parent,rule),q in checks.items():
  robust=q[-1];one,span=q[-2];prev=np.array(q[:-2]);wins=int(prev.all(1).sum())
  gates.append(dict(branch=br,h=h,base=parent,rule=rule,wins_one=sum(prev[:,0]),wins_span=sum(prev[:,1]),outer_one=int(one),outer_span=int(span),robust=int(robust),wins=wins,passed=int(one and span and robust and 4*wins>=3*len(prev))))
 assert (len(total),len(gates),len(inf))==(432,48,816)
 for name,rows in [('totals',total),('days',dailyrows),('yearpart',years),('influence',inf),('gate',gates)]:output(name,rows)
 print('PASS')
if __name__=='__main__':run()
