from core727 import *
from run726 import D,P,repo,source,frozen,load,periods,subprocess,pd,hashlib,INPUT
card='docs/plany/gibrid/kartochki/K730_krug727.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','48ac191f1:'+card],cwd=D)
def check():
 frozen('SYNTH727.txt')
 assert '\nOK\n' in (D/'TEST727_0.txt').read_text()
 frozen('FREEZE726.txt')
 for tag,sha in [('calendar','1bf15763e0c938e90e71ba07208ca1a783b4dbfb1db80770762de52e9b0d06c8'),('summary','9bb20dd206372f5daa28ef509abad29537b0a21b1019939795875e2fa33a53bf')]:
  assert hashlib.sha256((P/f'early_726/{tag}.csv').read_bytes()).hexdigest()==sha
  print('prior',tag,sha)
def run():
 check()
 ix=['branch','block','h','ticker']
 old=load(D/'summary726.csv').set_index(ix)
 cal=load(D/'calendar726.csv').set_index(ix)
 sums=[];paths=[];terms=[]
 for br,y in [('full',2016),('T2019',2018)]:
  axes,ds,xp=source(y,br)
  times=[];updates=[]
  for b in periods(y):
   start=np.datetime64(b.start_time,'D');end=np.datetime64(b.end_time,'D')
   use=(ds>=start)&(ds<=end);days=ds[use];F=xp[use]
   data,d,seen=block(axes,days,F)
   k=len(days)//2
   p,small,mask=block([(t[t<days[k]],rv[t<days[k]]) for t,rv in axes],days[:k],F[:k])
   np.testing.assert_equal(small,d[:k]);np.testing.assert_equal(mask,seen[:k])
   live=seen.any((1,2))
   updates.append(d[live]);times.append(days[live])
   for (i,h),(s,v,state,z) in data.items():
    key=br,str(b),h,NAMES[i]
    assert len(v)==old.at[key,'n'] and old.at[key,'zeros']==0
    assert list(cal.loc[key])==[str(s[0]),str(s[-1]),str(v[0]),str(v[-1])]
    for a,l in zip(p[i,h],data[i,h]):np.testing.assert_equal(a,l[v<days[k]])
    for tag,a in [('all',np.full(len(v),'all')),('t',state.astype(str)),('month',v.astype('datetime64[M]').astype(str))]:
     for val in np.unique(a):
      part=z[a==val]
      for rule,vec in zip(laws,part.T):
       sums.append(dict(zip(ix,key),axis=tag,key=str(val),law=rule,n=len(vec),log=fsum(vec)))
  t=np.concatenate(times);d=np.concatenate(updates)
  assert len(t)==len(d) and (t[1:]>t[:-1]).all()
  for rule,h,path,stats in trajectory(d):
   paths.extend(dict(branch=br,v=str(day),law=rule,h=h,log=val) for day,val in zip(t,path))
   terms.append(dict(branch=br,law=rule,h=h,**stats))
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(D/'source636.csv'),check_exact=True)
 flags=[dict(law=k,passed=int(all(min(a['low'],a['log'])>=log(300) for a in terms if a['law']==k and a['h']==0))) for k in 'ELM']
 for tag,val in [('sums',sums),('path',paths),('end',terms),('gate',flags)]:
  print(tag,len(val))
  pd.DataFrame(val).to_csv(D/(tag+'727.csv'),mode='x',index=False)
 print(pd.DataFrame(terms).query('h==0').to_string(index=False))
 print(flags)
 print('PASS')
if __name__=='__main__':run()
