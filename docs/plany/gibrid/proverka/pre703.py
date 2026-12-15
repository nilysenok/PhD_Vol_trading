from core703 import *
from pre696 import D,repo,P,pd,subprocess,read,INPUT,frame,parts,check
import core618 as old
from run592 import sha
card='docs/plany/gibrid/kartochki/K706_krug703.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','b42d43dfd:'+card],cwd=D)
def frozen(file):
 subprocess.run(['shasum','-a','256','-c',file],cwd=D,check=True)
def write(tag,entries):pd.DataFrame(entries).to_csv(D/(tag+'703.csv'),mode='x',index=False)
def restore():
 frozen('SYNTH703.txt')
 assert 'Ran 4 tests' in (D/'TEST703_0.txt').read_text() and '\nOK\n' in (D/'TEST703_0.txt').read_text()
 check()
 ref=frame('freeze').set_index(['branch','block','h','rule']).sha256
 sigs=0
 for branch,end in [('full',2016),('T2019',2018)]:
  raw=read(end)
  for year in range(2015,end+1):
   batch=[];timeline=[]
   for p in parts(year,end):
    edge=np.datetime64(p.start_time,'D')
    part=raw[raw.date<=p.end_time]
    days=np.unique(part[part.date>=p.start_time].date.to_numpy(dtype='datetime64[D]'))
    ax=old.axis(part)
    xp=old.signals(ax,edge,days)[1]
    for m,h in enumerate(H):
     assert sha(xp[:,:,m])==ref.loc[branch,str(p),h,'XP'];sigs+=1
    timeline.extend(days);batch.append(xp)
   days=np.array(timeline)
   assert all(str(t)[:4]==str(year) for t in days)
   snap=observe(ax,days,np.concatenate(batch))
   meta=dict(branch=branch,year=year)
   cv=seal(meta,ax,days,snap)
   print(meta,len(days),min(o['usable'] for o in cv),flush=True)
   yield meta,ax,days,snap,cv
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),frame('source'))
 assert sigs==54
 print('PASS XP',sigs)
if __name__=='__main__':
 slots=[x for *_,rows in restore() for x in rows]
 assert len(slots)==306
 write('coverage',slots)
 print('PASS',len(slots))
