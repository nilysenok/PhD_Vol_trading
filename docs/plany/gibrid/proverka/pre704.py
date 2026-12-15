from core704 import *
from pre703 import D,P,repo,read,frame,check,parts,old,INPUT,pd,subprocess,sha,hashlib
card='docs/plany/gibrid/kartochki/K707_krug704.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','be93c81c4:'+card],cwd=D)
def frozen(path):
 subprocess.run(['shasum','-a','256','-c',path],cwd=D,check=True)
def write(tag,entries):pd.DataFrame(entries).to_csv(D/(tag+'704.csv'),mode='x',index=False)
def restore():
 frozen('SYNTH704.txt')
 assert '\nOK\n' in (D/'TEST704_1.txt').read_text()
 check()
 ref=frame('freeze').set_index(['branch','block','h','rule']).sha256
 assert hashlib.sha256((D/'coverage703.csv').read_bytes()).hexdigest()+'  coverage703.csv' in (D/'PREFREEZE703.txt').read_text()
 calendar=pd.read_csv(D/'coverage703.csv').set_index(['branch','year','h','ticker'])
 sigs=0;cells=0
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
   days=np.array(timeline);xp=np.concatenate(batch)
   snap=observe(ax,days,xp)
   for row in seal(dict(branch=branch,year=year),ax,days,snap):
    saved=calendar.loc[branch,year,row['h'],row['ticker']]
    assert all(row[k]==saved[k] for k in saved.index);cells+=1
   yield branch,year,end,ax,days,xp,snap
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),frame('source'))
 assert sigs==54 and cells==306
 print('PASS XP',sigs,'codes',cells)
def phase1():
 rows=[]
 for branch,y,end,ax,days,xp,snap in restore():
  if y==2015:cal=[];xp0=[];sn=[]
  cal.extend(days);xp0.append(xp);sn.append(snap)
  timeline=np.array(cal);data=np.concatenate(xp0)
  feats=tuple(np.concatenate(group) for group in zip(*sn))
  for p in parts(y,end):
   cut=np.datetime64(p.start_time,'D')
   stop=np.datetime64(p.end_time,'D')
   prev=timeline<cut
   phys=[(d[d<cut],v[d<cut]) for d,v in ax]
   shorter=observe(phys,timeline[prev],data[prev])
   for x,z in zip(shorter,feats):np.testing.assert_equal(x,z[prev])
   train=training(timeline[prev],phys,cut,shorter,data[prev])
   here=(timeline>=cut)&(timeline<=stop)
   key=dict(branch=branch,block=str(p))
   rows.extend(support(train,key,feats[2][here]))
   print(key,flush=True)
 assert len(rows)==918
 flags=gate(rows)
 for row in flags:print(row)
 write('support',rows);write('gate',flags)
 print('PASS',len(rows))
if __name__=='__main__':phase1()
