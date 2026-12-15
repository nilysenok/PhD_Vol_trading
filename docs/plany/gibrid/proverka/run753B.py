from precise753B import *
from pre744 import stream,D,repo,P,seal,load,pd,subprocess,hashlib
card='docs/plany/gibrid/kartochki/K756_krug753.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','a62cbfbee:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}753B.csv'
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
from concurrent.futures import ProcessPoolExecutor
cardb='docs/plany/gibrid/kartochki/K756B_krug753.md'
assert (repo/cardb).read_bytes()==subprocess.check_output(['git','show','41ef05d2d:'+cardb],cwd=D)
def projected(block):
 res,err=projection(block)
 return [{k:mp.nstr(v,39) if type(v)==mp.mpf else v for k,v in z.items()} for z in res],mp.nstr(err,10)
def solve():
 seal('SYNTH753B.txt');seal('STOP753.txt')
 assert (D/'TEST753B_1.txt').read_text().endswith('OK\n')
 ref=load(D/'support744.csv').set_index(['branch','block','h'])
 rows=[];gates=[]
 work=[]
 with ProcessPoolExecutor(max_workers=3) as pool:
  for key,cal,s,cut in stream():
   for h,f in features(s,cal,cut).items():
    work.append((key,cal,s,cut,h,pool.submit(projected,f))) 
  for key,cal,s,cut,h,fut in work:
   stats3,err=fut.result()
   print(key,h,err,flush=True)
   sha=hashlib.sha256(civil(s[:,None]+np.arange(1,67)).tobytes()).hexdigest()

   rec,path=calendar(cal,s,cut,h)
   assert rec==ref.loc[key['branch'],key['block'],h].to_dict()
   ready=rec.pop('active')
   v=path[:,-1];actual=civil(v)
   old=np.unique(np.concatenate([t[t<cut][h:] for t in cal]))
   nz=civil(old).sum(0)
   for j,stats in enumerate(stats3):
    yes=actual[:,j].astype(bool)
    yp=len(np.unique(v[yes]));no=len(np.unique(v[~yes]))
    weak=int(ready and min(yp,no)>0)
    strong=int(weak and yp>=2 and nz[j]>=2 and stats['rank']==stats['without']+1 and mp.mpf(stats['rms'])>mp.mpf('1.e-6'))
    rows.append(dict(**key,h=h,phase=phases[j],sha256=sha,**rec,positive=yes.sum(),negative=(~yes).sum(),yesdates=yp,nodates=no,minyes=np.bincount(path[yes,1],minlength=17).min(),oldyes=nz[j],**stats,weak=weak,strong=strong))
 x=output('support',rows)
 for (br,h,p),g in x.groupby(['branch','h','phase']):
  r=dict(branch=br,h=h,phase=p)
  for tag in ('weak','strong'):
   t=g[tag].to_numpy()
   k=t[:-1].sum()
   r.update({tag+'wins':k,tag+'outer':t[-1],tag:int(t[-1] and 4*k>=3*(len(t)-1))})
  gates.append(r)
 g=output('gate',gates)
 for tag in ['support','gate']:
  old=load(D/f'{tag}753.csv')
  fresh=load(D/f'{tag}753B.csv')
  for col in old:
   if col not in ('rms','mean','square','tail'):
    assert old[col].equals(fresh[col]),col
 print('old integer changes',0)
 print('PASS')
if __name__=='__main__':solve()
