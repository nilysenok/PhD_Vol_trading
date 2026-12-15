from run768B import D,P,repo,INPUT,subprocess,load,seal,hashlib,put,inputs,markets,check_trim
from core769 import *
card='docs/plany/gibrid/kartochki/K772_krug769.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','af37b7ca9:'+card],cwd=D)
def output(tag,rec):
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 put(D/f'{tag}769.csv',buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def stream():
 seal('SYNTH769.txt');seal('FREEZE768.txt')
 assert (D/'TEST769_0.txt').read_text().endswith('OK\n')
 prev=load(D/'support768.csv').query("signal=='d'").set_index(['branch','block','h'])
 assert load(D/'gate768.csv').query("signal=='d'").fpassed.all()
 INPUT.clear();past=None
 for br,year in [('full',2016),('T2019',2018)]:
  grids=markets(year)
  a,rec=inputs(year)
  cal=[{d:row for d,(_,row) in zip(ds,prices(ds,s,x))} for ds,s,x,y,nm in rec]
  days=np.unique(a.date.to_numpy(dtype='datetime64[D]'))
  ext=external(grids)
  hs=aligned(cal,ext,days)
  if past is not None:
   for (d,v),(dd,w) in zip(past,hs):
    np.testing.assert_equal(d,dd[:len(d)]);np.testing.assert_equal(v,w[:len(d)])
  past=hs
  data=np.concatenate([v for d,v in hs]).astype('<i8')
  assert len(data)==len(a)
  assert hashlib.sha256(data.tobytes()).hexdigest()==load(D/'files768.csv').set_index('branch').at[br,'sha256']
  hist={h:[[] for i in NAMES] for h in H}
  for p in [*pd.period_range('2015Q1',f'{year-1}Q4',freq='Q'),pd.Period(year,freq='Y')]:
   block=str(p);cut=np.datetime64(p.start_time,'D')
   s=days[(days>=cut)&(days<=np.datetime64(p.end_time,'D'))]
   for t in (s[0],s[-1]):check_trim(rec,grids,hs,t)
   daily=query(hs,s)
   x=features(daily);dig=hashlib.sha256(x.tobytes()).hexdigest()
   for h in H:
    z=prev.loc[br,block,h]
    assert hashlib.sha256(daily.tobytes()).hexdigest()==z.sha256
    y,v,m=label(a,s,h)
    old=hist[h]
    assert sum(map(len,old))==z.n
    assert len({r[0] for data in old for r in data})==z.days
    if z.n:assert str(max(r[1] for data in old for r in data))==z['last']
    recs=[];origins=set()
    for i,nm in enumerate(NAMES):
     use,meta=archive(old[i],cut)
     origins.update(r[0] for r in use)
     recs.append(dict(branch=br,block=block,h=h,ticker=nm,**meta,**inspect(x[:,i],use,y[:,i]>0),sha256=dig))
    names=sum(d['n']>=2 for d in recs)
    ready=sum(d['eligible']>0 for d in recs)
    status=dict(branch=br,block=block,h=h,days=len(origins),names=names,ready=ready,active=int(z.strict and len(origins)>=22 and names==ready==17))
    yield status,recs
    if 'Q' in block:append(old,s,m,v,x,daily[:,:,51])
 src=D/'source636.csv'
 assert hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name in (D/'SHA636.txt').read_text()
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(src),check_exact=True)
def main():
 support=[];personal=[];gate=[]
 for st,r in stream():support.append(st);personal.extend(r)
 for (br,h),t in pd.DataFrame(support).groupby(['branch','h']):
  a=t.active.to_numpy()
  gate.append(dict(branch=br,h=h,wins=a[:-1].sum(),outer=a[-1],passed=int(a[-1] and 4*sum(a[:-1])>=3*(len(a)-1))))
 for tag,x in [('personal',personal),('support',support),('gate',gate)]:output(tag,x)
 print('PASS')
if __name__=='__main__':main()
