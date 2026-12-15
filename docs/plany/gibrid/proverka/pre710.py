from core710 import *
from source710 import D,repo,P,pd,subprocess,panel,INPUT,BARS,hashlib
from core687 import labels as targets0
from run592 import read
card='docs/plany/gibrid/kartochki/K713_krug710.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','ff9923aa2:'+card],cwd=D)
def frozen(path):subprocess.run(['shasum','-a','256','-c',path],cwd=D,check=True)
def write(tag,entries):pd.DataFrame(entries).to_csv(D/(tag+'710.csv'),mode='x',index=False)
def periods(y):return [*pd.period_range('2015Q1',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]
def features710(y,br,save=False):
 cal=[];rows=[]
 for i,(ds,bodies,dates) in enumerate(panel(y)):
  if not i:
   ds0=dates
   history=np.full((len(dates),17,51),np.nan)
  np.testing.assert_equal(ds0,dates)
  cal.append(ds);history[dates.searchsorted(ds),i]=bodies
 assert not np.isfinite(history[dates==BAD]).any()
 dates=ds0[ds0>=np.datetime64('2015-01-01')]
 points=[]
 for b in periods(y):
  start=np.datetime64(b.start_time,'D');end=np.datetime64(b.end_time,'D')
  points.extend(np.flatnonzero((dates>=start)&(dates<=end))[[0,-1]])
 c,x=features(history,ds0.searchsorted(dates),points)
 for year in range(2015,y+1):
  use=(dates>=np.datetime64(f'{year}-01-01'))&(dates<np.datetime64(f'{year+1}-01-01'))
  for i,name in enumerate(NAMES):
   a=c[use,i];u=x[use,i]
   row=dict(branch=br,year=year,ticker=name,requests=len(a),ready=a[:,2].sum(),donors=a[:,0].sum(),matches=a[:,1].sum(),single=(a[:,0]==1).sum(),sha256=hashlib.sha256(a.astype('<i4').tobytes()).hexdigest())
   for j,w in enumerate(u.T):row.update({f'x{j}_sum':fsum(w),f'x{j}_sq':fsum(w*w)})
   rows.append(row)
 if save:pd.DataFrame(rows).to_csv(D/'annual710.csv',mode='x' if y==2016 else 'a',index=False,header=(y==2016))
 else:pd.testing.assert_frame_equal(pd.DataFrame(rows),pd.read_csv(D/'annual710.csv',float_precision='round_trip').query('branch==@br').reset_index(drop=True),check_exact=True)
 return dates,cal,design710(c,x)
def run():
 frozen('SYNTH710.txt')
 assert '\nOK\n' in (D/'TEST710_1.txt').read_text()
 rows=[];gates=[]
 for br,y in [('full',2016),('T2019',2018)]:
  days,ds,X=features710(y,br,True)
  raw=read(y)
  for period in periods(y):
   cut=np.datetime64(period.start_time,'D')
   ax=axis(raw[raw.date<period.start_time])
   for cal,(d,r) in zip(ds,ax):np.testing.assert_equal(cal[cal<cut],d)
   v=targets0(days,ds,cut)
   current=(days>=cut)&(days<=np.datetime64(period.end_time,'D'))
   for m,h in enumerate(H):
    for sub in valid(X[current],days,ax,cut,X,v[:,:,m],h):
     rows.append(dict(branch=br,block=str(period),h=h,**sub))
  for h in H:
   ok=[int(all(r['active'] for r in rows if r['branch']==br and r['block']==str(p) and r['h']==h)) for p in periods(y)]
   wins=sum(ok[:-1]);n=len(ok)-1
   gates.append(dict(branch=br,h=h,n=n,wins=wins,outer=ok[-1],passed=int(ok[-1] and wins*4>=n*3)))
 for tag,x in [('source',INPUT),('bars',BARS)]:
  ref=(D/(tag+'636.csv'))
  assert hashlib.sha256(ref.read_bytes()).hexdigest()+'  '+ref.name in (D/'SHA636.txt').read_text()
  expected=pd.read_csv(ref)
  got=pd.DataFrame(x).drop_duplicates().reset_index(drop=True)
  pd.testing.assert_frame_equal(got,expected,check_exact=True)
 assert len(rows)==918
 print(pd.DataFrame(gates))
 write('support',rows);write('gate',gates)
 print('PASS' if all(g['passed'] for g in gates) else 'STOP')
if __name__=='__main__':run()
