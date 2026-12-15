from pre700a import *
from run696 import restore,outcomes
def main():
 assert 'PASS 72' in (D/'AUDIT700_0.txt').read_text()
 assert subprocess.run(['shasum','-a','256','-c','PREFREEZE700a.txt'],cwd=D).returncode==0
 hist=restore()
 allrows=[[],[],[]];sub=[];prev={}
 for branch,year,ax,v,xp,t in hist:
  if year==2015:
   n=0;sums=np.zeros((17,3));hits={ch:sums.copy() for ch in 'SVA'}
  rows,ix=quarters([u for u,_ in ax],year)
  sub.extend(dict(branch=branch,**d) for d in rows)
  raw=outcomes(ax,v,xp);codes=events(t,xp)
  border=np.datetime64(f'{year}-01-01')
  count=0;direct=np.zeros_like(sums);nums={ch:direct.copy() for ch in codes}
  for br,yr,axes,v0,f,g in hist:
   if br!=branch or yr>=year:continue
   assert np.all(v0<border)
   cut=[(d[d<border],r[d<border]) for d,r in axes]
   val=outcomes(cut,v0,f);count+=len(v0)
   direct+=val.sum(0)
   for ch,code in events(g,f).items():nums[ch]+=code.sum(0)
  assert n==count
  np.testing.assert_equal(sums,direct)
  for ch in codes:np.testing.assert_equal(hits[ch],nums[ch])
  result=assess(branch,year,n,sums,hits,ix,raw,codes)
  for key,rows in enumerate(result):
   if year==2015:
    p=[{k:v for k,v in x.items() if k!='branch'} for x in rows]
    assert prev.setdefault(key,p)==p
   allrows[key].extend(rows)
  n+=len(raw);sums+=raw.sum(0)
  for ch in hits:hits[ch]+=codes[ch].sum(0)
 assert pd.DataFrame(sub).to_csv(index=False)==(D/'coverage700.csv').read_text()
 assert list(map(len,allrows))==[3888,216,54]
 for tag,rows in zip(['profile','quarter','annual'],allrows):plots(tag,rows)
 x=pd.DataFrame(allrows[2]);print(x[(x.branch=='full')&(x.year==2016)|(x.year==2018)].to_string(index=False))
 print('PASS')
if __name__=='__main__':main()
