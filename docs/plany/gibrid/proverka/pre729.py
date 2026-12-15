from core729 import *
from pre728 import D,P,repo,archive,frozen,load,pd,subprocess,sha
card='docs/plany/gibrid/kartochki/K732_krug729.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','6a8945a99:'+card],cwd=D)
def write(tag,entries):pd.DataFrame(entries).to_csv(D/(tag+'729.csv'),index=False,mode='x')
def coverage(meta,days,z,cuts,h):
 info=geometry(z,h)
 for ix,alt in cuts:
  for a,b in zip(info,geometry(alt,h)):np.testing.assert_equal(a[[ix]],b)
 d=z[1];m=info[-1];count=info[-2];rows=[]
 begin=np.datetime64(pd.Period(meta['block']).start_time,'D')
 for j,r in enumerate(RULES[6:]):
  use=m[:,:,j];pool=len(np.unique(d[use]))
  for i,name in enumerate(NAMES):
   ok=use[:,i];u=d[ok,i];k=count[ok,i]
   rows.append(dict(**meta,h=h,rule=r,ticker=name,requests=len(days),active=len(k),dates=len(np.unique(u)),pool=pool,before=int((u<begin).sum()),minimum=k.min() if len(k) else None,maximum=k.max() if len(k) else None))
 return rows,int(all(row['dates']>=2 and row['pool']>=22 for row in rows))
def run():
 frozen('SYNTH729.txt');frozen('PREFREEZE728.txt')
 assert '\nOK\n' in (D/'TEST729_0.txt').read_text()
 ref=load(D/'replay728.csv').set_index(['branch','block','h'])
 rows=[];steps={}
 for meta,days,z,parent,cuts,axes,raw in archive():
  br,b=meta.values()
  for j,h in enumerate(H):
   assert sha(z[0][:,:,j])==ref.at[(br,b,h),'sha']
   entries,ok=coverage(meta,days,z,cuts,h)
   steps.setdefault((br,h),[]).append(ok)
   rows+=entries
 gate=[]
 for (br,h),s in steps.items():
  n=len(s)-1;w=sum(s[:-1]);out=s[-1]
  gate.append(dict(branch=br,h=h,n=n,wins=w,outer=out,passed=int(w*4>=n*3 and out)))
 assert len(rows)==2754
 write('support',rows);write('gate',gate)
 print(pd.DataFrame(rows).groupby(['branch','h','rule']).agg(dict(active='sum',before='sum',minimum='min',maximum='max')))
 print(pd.DataFrame(gate))
 print('PASS' if min(t['passed'] for t in gate) else 'STOP')
if __name__=='__main__':run()
