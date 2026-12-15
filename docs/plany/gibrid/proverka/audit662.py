from score662 import *
import statistics
mine=load(D/'graph662.csv')
primary=load(P/'early_662/graph.csv')
for year in [2016,2018]:
 raw,ds,values,tape=panel(year)
 x,graph,counts,theta,tr,sigma,ok=values
 ready=mine[(mine.block==str(year))&(mine.ready==1)]
 auth=primary[(primary.block==str(year))&(primary.ready==1)]
 for name,t in [('independent',ready),('primary',auth)]:
  print(year,name,'n',len(t),'nonzero',sum(t.e!=0),'mean abs e',t.e.abs().mean(),'max abs e',t.e.abs().max(),'D abs mean',t.D.abs().mean(),flush=True)
 a=auth.set_index(['s','ticker'])
 scalar=0;worst=0
 for row in ready.itertuples():
  i=NAMES.index(row.ticker);d=ds.searchsorted(np.datetime64(row.s))-1
  peers=[j for j in range(len(NAMES)) if int(row.mask)&(1<<j)]
  def A(j):
   ts,op,p=tape[j]
   b=np.searchsorted(ts,ds[d])
   assert int(ts[b].astype('datetime64[s]').astype(int))==row.start and int(ts[b-1].astype('datetime64[s]').astype(int))==row.prior
   assert p[b]==op[b]
   rate=np.log(p[b]/op[b])
   return rate/(sigma[d,j]+abs(rate))
  e=A(i)-statistics.median(A(j) for j in peers)
  z=x[d,i]
  assert z[0]==z[6]==0 and z[12]==z[15]==z[16]==abs(row.D)
  scalar+=e!=0
  worst=max(worst,abs(e-row.e),abs(e-a.loc[(row.s,row.ticker),'e']))
 assert worst<=1.e-12
 print(year,'direct O1,C1',scalar,'nonzero; max abs error',worst,flush=True)
print('PASS')
