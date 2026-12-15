from core753 import *
from pre744 import stream,D,repo,P,seal,load,pd,subprocess,hashlib
card='docs/plany/gibrid/kartochki/K756_krug753.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','a62cbfbee:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}753.csv'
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
 seal('SYNTH753.txt')
 assert (D/'TEST753_0.txt').read_text().endswith('OK\n')
 ref=load(D/'support744.csv').set_index(['branch','block','h'])
 rows=[];gates=[]
 for key,cal,s,cut in stream():
  sha=hashlib.sha256(civil(s[:,None]+np.arange(1,67)).tobytes()).hexdigest()
  for h,block in panel(s,cal,cut).items():
   rec,path=calendar(cal,s,cut,h)
   assert rec==ref.loc[key['branch'],key['block'],h].to_dict()
   ready=rec.pop('active')
   v=path[:,-1];actual=civil(v)
   old=np.unique(np.concatenate([t[t<cut][h:] for t in cal]))
   nz=civil(old).sum(0)
   for j,stats in enumerate(geometry(block)):
    yes=actual[:,j].astype(bool)
    yp=len(np.unique(v[yes]));no=len(np.unique(v[~yes]))
    weak=int(ready and min(yp,no)>0)
    strong=int(weak and yp>=2 and nz[j]>=2 and stats['rank']==stats['without']+1 and stats['rms']>1.e-6)
    rows.append(dict(**key,h=h,phase=phases[j],sha256=sha,**rec,positive=yes.sum(),negative=(~yes).sum(),yesdates=yp,nodates=no,minyes=np.bincount(path[yes,1],minlength=17).min(),oldyes=nz[j],**stats,weak=weak,strong=strong))
 x=output('support',rows)
 for (br,h,p),g in x.groupby(['branch','h','phase']):
  r=dict(branch=br,h=h,phase=p)
  for tag in ('weak','strong'):
   t=g[tag].to_numpy()
   k=t[:-1].sum()
   r.update({tag+'wins':k,tag+'outer':t[-1],tag:int(t[-1] and 4*k>=3*(len(t)-1))})
  gates.append(r)
 output('gate',gates)
 print('PASS')
if __name__=='__main__':solve()
