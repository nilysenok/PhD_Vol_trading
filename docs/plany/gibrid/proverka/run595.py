"""K598 own freeze. Restricted A558/S01 readers reused from independent K597."""
from run594 import D,P,repo,stream,sha,INPUT,sources,candles
from core595 import *
import pandas as pd
import subprocess
card='docs/plany/gibrid/kartochki/K598_krug595.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','bf53cba71:'+card],cwd=D)
assert 'Ran 26 tests' in (D/'TEST595_1.txt').read_text() and '\nOK\n' in (D/'TEST595_1.txt').read_text()
def write(tag,items):
 pd.DataFrame(items).to_csv(D/(tag+'595.csv'+('.gz' if tag in ('paths','prior','raw') else '')),index=False,mode='x')

def profile(src,axes,br,save):
 path=[];exact=[];bits=[]
 for i,((ts,p),(ds,y)) in enumerate(zip(src,axes)):
  days,rows,x=features(ts,p,NAMES[i])
  np.testing.assert_array_equal(ds,days)
  bits.append(x)
  if not save:continue
  start=ts.searchsorted(ds);end=np.r_[start[1:],len(ts)]
  for j,(n,pairs,runs,data,bad) in enumerate(rows):
   key=dict(branch=br,ticker=NAMES[i],day=str(ds[j]))
   fields=dict(**key,pairs=pairs,runs=runs,bad=bad)
   row=dict(**key,steps=n,gaps=end[j]-start[j]-1-n,nz=data[2][1][1])
   for k,(a,b) in enumerate(sum(data,())):
    fields['num'+str(k)]=a;fields['den'+str(k)]=b
    present=not bad and all(term[1] for term in data[k//2])
    row['x'+str(k)]=a/b if present else np.nan
    row['b'+str(k)]=x[j,k//2,k%2]
   path.append(row);exact.append(fields)
 return bits,path,exact
def prior_archive(a,y,branch):
 records=[];history=[]
 for quarter in pd.period_range('2014Q4',f'{y-1}Q4',freq='Q'):
  c=np.datetime64(quarter.start_time,'D')
  stop=np.datetime64((quarter+1).start_time,'D')
  before=[(d[d<stop].copy(),z[d<stop].copy()) for d,z in a]
  segment=historical(before,c,stop)
  history.extend(segment)
  for i,j,day,mu,v,f,r,w,z in segment:
   assert c<=day<stop and a[i][0][j]==day
   assert np.isnan(r)==(NAMES[i]=='IRAO' and day==BAD)
   records.append(dict(branch=branch,block=str(quarter),ticker=NAMES[i],day=str(day),a=mu,V=v,F=f,r=r,Z=z))
 return history,records

def generate(save):
 last=None
 for branch,block,raw,sub,dates,c in stream():
  if last!=branch:
   y=2016 if branch=='full' else 2018
   a=axis(raw)
   src=candles(y,raw)
   bits,records,exact=profile(src,a,branch,save)
   history,pr=prior_archive(a,y,branch)
   last=branch
  else:records=[];exact=[];pr=[]
  hist=[z for z in history if z[2]<c]
  assert all(d<c for i,j,d,*_ in hist)
  coef,stats=estimate(hist,bits,c)
  F,t,st,count=replay(a,bits,c,dates,coef,True)
  if save:
   for j in (0,-1):
    stamp=dates[j]
    cut=axis(raw.loc[raw.date<pd.Timestamp(stamp)].copy())
    bs=[b[:len(d)].copy() for b,(d,_) in zip(bits,cut)]
    k0,s0=estimate(hist,bs,c)
    np.testing.assert_array_equal(k0,coef)
    F0,t0,st0,_=replay(cut,bs,c,dates[:len(dates) if j else 1],k0,False)
    for h in H:np.testing.assert_array_equal(F0[h][-1],F[h][j])
    np.testing.assert_array_equal(t0[-1],t[j]);np.testing.assert_array_equal(st0[-1],st[j])
   for i,((ts,price),(ds,rv)) in enumerate(zip(src,a)):
    lo,hi=ds.searchsorted([dates[0],dates[-1]+np.timedelta64(1,'D')])
    for ix in [lo,hi-1]:
     assert hi>lo and ix>=6
     l,r=ts.searchsorted([ds[ix-6],ds[ix]])
     days,local,_=features(ts[l:r].copy(),price[l:r].copy(),NAMES[i])
     np.testing.assert_array_equal(days,ds[ix-6:ix])
     np.testing.assert_array_equal(signal(local),bits[i][ix])
  yield dict(branch=branch,block=block),dates,sub,F,t,count,stats,records,exact,pr

def freeze():
 tables={k:[] for k in ('freeze','counts','params','paths','raw','prior')}
 shared={}
 for meta,dates,sub,F,t,count,stats,paths,exact,pri in generate(True):
  print(meta,flush=True)
  for key,data in [('prior',pri),('paths',paths),('raw',exact)]:tables[key].extend(data)
  for r in stats:
   tables['params'].append(dict(**meta,ticker=r['ticker'],signal=r['signal'],group=('M0','M1','D0','D1','F')[r['cell']],n=r['n'],sumz=r['sumZ'],t=r['t'],shape=r['k'],floor=int(r['bound']),r=r['avg'],power=r['avgw'],adjusted=r['cv'],high=r['peak'],share=r['share'],ready=int(r['ok'])))
  for h in H:
   xp=F[h][:,:,1]
   for j,rule in enumerate(('B',)+RULES):
    f=F[h][:,:,j];digest=sha(f)
    assert shared.setdefault((meta['block'],h,rule),digest)==digest
    tables['freeze'].append(dict(**meta,h=h,rule=rule,days=len(dates),sha256=digest))
    if j:
     delta=(abs(f-xp)>1e-14+1e-10*abs(xp)).sum(axis=0)
     for i,ticker in enumerate(NAMES):
      tables['counts'].append(dict(**meta,h=h,ticker=ticker,rule=rule,updates=int(count[i,j-1]),changed=int(delta[i])))
 assert len(tables['freeze'])==594 and len(shared)==462
 tables.update(bars=sources,input=INPUT)
 for tag,x in tables.items():
  write(tag,x);print(tag,len(x))
 print('PASS 36 truncated S01 prefixes, 612 feature edges, 4 repeated blocks')
if __name__=='__main__':freeze()
