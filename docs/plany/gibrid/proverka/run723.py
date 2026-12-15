from core723 import *
from run592 import D,repo,P,INPUT,read,sha,pd,subprocess,hashlib
from pre713 import load,periods
card='docs/plany/gibrid/kartochki/K726_krug723.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','248d56294:'+card],cwd=D)
def frozen(tag):subprocess.run(['shasum','-a','256','-c',tag],cwd=D,check=True)
def stream():
 p=P/'early_722/ledger.csv'
 assert hashlib.sha256(p.read_bytes()).hexdigest()=='fc160bfbae4042cb01b08309c1b32ba1763d00d5484e8a851689caba062d8150'
 table=load(p)
 assert len(table)==1242
 with (D/'STREAM723_0.txt').open('xb') as err:
  z=subprocess.run(['python3','-W','error','-m','models_v2.gl3v.gibrid.screen722','--release','--check','--stream'],cwd=repo,stdout=subprocess.PIPE,stderr=err)
 assert z.returncode==0
 raw=z.stdout;stamp=hashlib.sha256(raw).hexdigest()
 assert len(raw)==14169840 and stamp=='005f9ec1a50d5cea7a74112f24fccc97b1cfceb15ef6d575108f56f62098dacd'
 bank={};j=0
 for r in table.itertuples():
  end=j+r.days*17*8
  assert hashlib.sha256(raw[j:end]).hexdigest()==r.sha256
  if r.rule in ('XP','AT','BT','CT'):
   key=r.branch,r.block,r.h,r.rule
   assert key not in bank
   bank[key]=np.frombuffer(raw[j:end],dtype='<f8').reshape(r.days,17)
  j=end
 assert j==len(raw) and len(bank)==216
 print('SHA',len(table),len(raw),stamp,flush=True)
 return bank,table.set_index(['branch','block','h','rule'])
def run():
 frozen('SYNTH723.txt');frozen('FREEZE722.txt')
 assert '\nOK\n' in (D/'TEST723_0.txt').read_text()
 bank,table=stream()
 rows=[];names=[]
 for br,y in [('full',2016),('T2019',2018)]:
  raw=read(y)
  for period in periods(y):
   b=str(period);start=np.datetime64(period.start_time,'D');end=np.datetime64(period.end_time,'D')
   ax=axis(raw.loc[raw.date<=pd.Timestamp(end)])
   d=np.unique(np.concatenate([t[t>=start] for t,r in ax]))
   t=previous(ax,d)
   for ix in (0,-1):
    sub=[(ds[ds<d[ix]],r[ds<d[ix]]) for ds,r in ax]
    np.testing.assert_equal(previous(sub,d[[ix]]),t[[ix]])
   for h in H:
    z,v=targets(ax,d,h)
    f=bank[br,b,h,'XP'];ref=table.loc[br,b,h,'XP']
    assert z.shape==f.shape and (z>0).sum()==ref.n
    for model in ('AT','BT','CT'):
     hdr=dict(branch=br,block=b,h=h,rule=model)
     g=bank[br,b,h,model]
     out,profile=parts(hdr,f,g,z,d,t,v,'Q' not in b)
     alt=table.loc[br,b,h,model]
     assert out[0]['n']==alt.n
     for a,w in [('q','loss'),('mae','mae'),('rmse','rmse')]:check(out[0][a],ref[w]-alt[w])
     rows.extend(out);names.extend(profile)
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(D/'source636.csv'),check_exact=True)
 for tag,entry in [('parts',rows),('profile',names)]:
  pd.DataFrame(entry).to_csv(D/(tag+'723.csv'),mode='x',index=False)
  print(tag,len(entry))
 print('PASS')
if __name__=='__main__':run()
