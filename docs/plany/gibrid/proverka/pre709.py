from core709 import *
from run708 import D,repo,P,pd,subprocess,panel,INPUT,BARS,hashlib,query,yearrow
from core687 import labels as targets0
from run592 import read
card='docs/plany/gibrid/kartochki/K712_krug709.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','9556f9b30:'+card],cwd=D)
def frozen(path):subprocess.run(['shasum','-a','256','-c',path],cwd=D,check=True)
def write(tag,entries):pd.DataFrame(entries).to_csv(D/(tag+'709.csv'),mode='x',index=False)
def periods(y):return [*pd.period_range('2015Q1',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]
def prior(tag):
 src=D/(tag+'708.csv')
 assert hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name in (D/'FREEZE708.txt').read_text()
 return pd.read_csv(src,dtype={'block':str},float_precision='round_trip')
def features709(y,br):
 points=[];data=[];rows=[]
 for i,(ds,en,days) in enumerate(panel(y)):
  if not points:
   for b in periods(y):
    start=np.datetime64(b.start_time,'D');end=np.datetime64(b.end_time,'D')
    points.extend(np.flatnonzero((days>=start)&(days<=end))[[0,-1]])
  c,z=query(ds,en,days,points)
  for year in range(2015,y+1):
   use=(days>=np.datetime64(f'{year}-01-01'))&(days<np.datetime64(f'{year+1}-01-01'))
   rows.append(yearrow(br,year,NAMES[i],c[use],z[use]))
  data.append((ds,c[:,8],z))
 annual=prior('annual')
 pd.testing.assert_frame_equal(pd.DataFrame(rows),annual[annual.branch==br].reset_index(drop=True),check_dtype=False,check_exact=True)
 return days,[item[0] for item in data],design(np.stack([item[1] for item in data],1),np.stack([item[2] for item in data],1))
def run():
 frozen('SYNTH709.txt');frozen('FREEZE708.txt')
 assert '\nOK\n' in (D/'TEST709_0.txt').read_text()
 rows=[];gates=[]
 for br,y in [('full',2016),('T2019',2018)]:
  days,ds,X=features709(y,br)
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
 fields=['branch','block','h','ticker','pairs','dates','pooled','usable']
 pd.testing.assert_frame_equal(prior('support')[fields],pd.DataFrame(rows)[fields],check_exact=True)
 assert len(rows)==918
 print(pd.DataFrame(gates))
 write('support',rows);write('gate',gates)
 print('PASS' if all(g['passed'] for g in gates) else 'STOP')
if __name__=='__main__':run()
