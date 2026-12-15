from pre696 import *
from core700 import *
card='docs/plany/gibrid/kartochki/K703_krug700.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','8a2468989:'+card],cwd=D)
def plots(tag,rows):
 pd.DataFrame(rows).to_csv(D/(tag+'700.csv'),mode='x',index=False)
def calendar():
 check()
 assert 'Ran 11 tests' in (D/'TEST700_0.txt').read_text() and '\nOK\n' in (D/'TEST700_0.txt').read_text()
 assert subprocess.run(['shasum','-a','256','-c','PREFREEZE696.txt'],cwd=D).returncode==0
 annual=[];rows=[]
 for branch,end in [('full',2016),('T2019',2018)]:
  raw=read(end)[['ticker','date']].copy()
  for year in range(2015,end+1):
   cal=axes(raw.loc[raw.date.dt.year<=year].copy())
   info,s,k,v=panel(cal,year)
   annual.append(dict(branch=branch,year=year,**info))
   data,ix=quarters(cal,year)
   rec,j=quarters(axes(raw),year)
   np.testing.assert_equal(ix,j);assert rec==data
   assert np.all(np.diff(v[:,0,:],axis=0)>np.timedelta64(0,'D'))
   for h in H:assert sum(a['n'] for a in data if a['h']==h)==info['complete']
   rows.extend(dict(branch=branch,**d) for d in data)
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),frame('source'))
 assert pd.DataFrame(annual).to_csv(index=False).encode()==(D/'coverage696.csv').read_bytes()
 print('PASS own coverage696 exact',hashlib.sha256((D/'coverage696.csv').read_bytes()).hexdigest())
 assert len(rows)==72
 print(pd.DataFrame(rows).query('h==22').to_string(index=False))
 assert pd.DataFrame(rows).to_csv(index=False).encode()==(D/'coverage697.csv').read_bytes()
 assert subprocess.run(['shasum','-a','256','-c','PREFREEZE697.txt'],cwd=D).returncode==0
 plots('coverage',rows);print('PASS')
if __name__=='__main__':calendar()
