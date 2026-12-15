from pre697 import *
from run696 import restore,outcomes
def main():
 assert 'PASS 72' in (D/'AUDIT697_1.txt').read_text()
 assert subprocess.run(['shasum','-a','256','-c','PREFREEZE697.txt'],cwd=D).returncode==0
 hist=restore()
 personal=[];quarter=[];intervals=[];summary=[];prev={};sub=[];ref={}
 for branch,year,ax,v,xp,t in hist:
  rows,ix=quarters([u for u,_ in ax],year)
  sub.extend(dict(branch=branch,**d) for d in rows)
  raw=outcomes(ax,v,xp);z=state(xp,t)[1]
  if year==2015:past={h:[] for h in H}
  for j,h in enumerate(H):
   for q in range(4):
    key=dict(branch=branch,quarter=f'{year}Q{q+1}',h=h)
    m,mu,g,b=margin(raw[ix==q,:,j],z[ix==q,:,j])
    if year==2015:
     np.testing.assert_equal(ref.setdefault((q,h),g),g)
    past[h].append(g)
    for i,name in enumerate(NAMES):
     personal.append(dict(**key,ticker=name,m=m[i],**dict(zip('DSVA',g[:,i]))))
    quarter.append(dict(**key,mu=mu,**dict(zip('DSVA',g[:,-1])),shift=g[3,-1]-g[1,-1],bound=b))
   for part,r in [('Y',past[h][-4:]),('P',past[h])]:
    key=dict(branch=branch,year=year,h=h,part=part)
    lo,hi,val,rec=interval(np.array(r))
    if part=='Y':annual=val
    else:
     if year==2015:np.testing.assert_equal(annual,val)
     else:assert ((val==0)|(np.sign(val)==np.sign(prev[h]))).all()
     assert ((val==0)|(np.sign(val)==np.sign(annual))).all()
     prev[h]=val
    for i,name in enumerate((*NAMES,'ALL')):
     fields={c+k:x[p,i] for p,c in enumerate('DSVA') for k,x in [('min',lo),('max',hi),('sign',val)]}
     intervals.append(dict(**key,ticker=name,**fields))
    summary.append(dict(**key,**rec))
 assert pd.DataFrame(sub).to_csv(index=False)==(D/'coverage697.csv').read_text()
 assert (len(personal),len(quarter),len(intervals),len(summary))==(1224,72,648,36)
 for item,rows in [('personal',personal),('quarter',quarter),('intervals',intervals),('summary',summary)]:plots(item,rows)
 print(pd.DataFrame(summary).to_string(index=False))
 print('PASS')
if __name__=='__main__':main()
