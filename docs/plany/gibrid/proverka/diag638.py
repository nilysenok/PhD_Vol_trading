from run638 import *
from core636 import stats as check_grid
cardD='docs/plany/gibrid/kartochki/K641_D.md'
assert (repo/cardD).read_bytes()==subprocess.check_output(['git','show','f0ab41750:'+cardD],cwd=D)
def stage(days,dates,obs):
 d=dates.searchsorted(days)-1
 assert np.min(d)>0
 X,prev,w,_=inputs(days,dates,obs)
 assert (prev==dates[d]).all()
 g=check_grid(obs[d,:,:,0])[:,:,2]>0
 peak=stats(obs[d,:,:,0])
 vector=np.zeros((len(d),17,6),int)
 vector[:,:,0]=1;vector[:,:,1]=g;vector[:,:,2]=peak[:,:,2]
 for idx,u in enumerate(d):
  history=obs[max(0,u-22):u]
  m=(history[:,:,:,1]>0)&np.isfinite(history[:,:,:,0])
  known=(m.sum(0)>=11)&np.any(m&(history[:,:,:,0]!=0),axis=0)
  cur=(obs[u,:,:,1]>0)&np.isfinite(obs[u,:,:,0])
  allok=known&cur
  rotated=known[:,(np.arange(51)+25)%51]
  for i in range(17):
   if not vector[idx,i,2]:continue
   slot=int(peak[idx,i,1])
   assert 1<=slot<=49
   sl=slice(slot-1,slot+2)
   direct=allok[:,sl].all(1)
   both=direct&rotated[:,sl].all(1)
   donors=[j for j in range(17) if j!=i and both[j]]
   assert X[idx,i,0]==len(donors)
   vector[idx,i,3:]=[direct[i],both[i],both[i] and len(donors)>=8]
 assert (np.diff(vector,axis=2)<=0).all()
 np.testing.assert_array_equal(vector[:,:,5],X[:,:,2])
 return vector
def test():
 dates=np.datetime64('2015-01-01')+np.arange(50)
 obs=np.ones((50,17,51,2));obs[10:22,0,26,1]=0;obs[10:22,1,1,1]=0
 obs[22,9:,0,1]=0
 days=dates[23:37]
 y=stage(days,dates,obs)
 np.testing.assert_array_equal(y[0,:3],[[1,1,1,1,0,0],[1,1,1,0,0,0],[1,1,1,1,1,0]])
 assert (y[-1,:,5]==1).all()
 for n in (1,len(days)):
  cut=dates<days[n-1]
  fake=obs.copy();fake[~cut]=np.nan
  for ds,p in [(dates,fake),(dates[cut],obs[cut])]:
   np.testing.assert_array_equal(stage(days[:n],ds,p),y[:n])
 assert not (np.diff(y.sum(0),axis=1)>0).any()
 print('stage, counts, future mutation, physical cuts PASS')
def history():
 assert 'physical cuts PASS' in (D/'DIAG_TEST638_0.txt').read_text()
 assert 'ValueError: unsupported' in (D/'SUPPORT638_0.txt').read_text()
 raw,dates,obs=panel(2016)
 data=axis(raw.loc[raw.date.dt.year<2016])
 support=pd.read_csv(D/'support638.csv').set_index(['block','h'])
 result=[]
 for b in blocks(2016)[1:-1]:
  days=dates[(dates>=b.start_time.to_datetime64())&(dates<=b.end_time.to_datetime64())]
  cut=dates<days[-1]
  flags=stage(days,dates[cut],obs[cut])
  for n in (1,len(days)):
   j=dates<days[n-1]
   a=stage(days[:n],dates[j].copy(),obs[j].copy())
   np.testing.assert_array_equal(a,flags[:n])
  for h in H:
   minima=[]
   for i,(ds,y) in enumerate(data):
    ids=np.flatnonzero((ds>=days[0])&(ds<=days[-1]))
    s=ds[ids[:-h][y[ids[h:]]>0]]
    assert (days[days.searchsorted(s)]==s).all()
    counts=flags[days.searchsorted(s),i].sum(0)
    assert (np.diff(counts)<=0).all()
    result.append(dict(block=str(b),h=h,ticker=NAMES[i],**dict(zip('total grid peak direct both active'.split(),counts))))
    minima.append(counts[-1])
   assert min(minima)==support.loc[(str(b),h),'current']
 assert len(result)==204
 write('diag',result)
 print('PASS 204 nested counts and 8 physical cuts')
if __name__=='__main__':test()
