from core789 import *
from run711 import D,P,repo,read,INPUT,subprocess,load,seal,hashlib,pd
from bars660 import digest,audit
card='docs/plany/gibrid/kartochki/K792_krug789.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','1f4c4eafb:'+card],cwd=D)
def inputs(year):
 cond=filters(year)
 a=read(year)
 end=f'{year}-12-31'
 ref=pd.read_csv(P/'g006/parts/a558/sources.csv')
 ref=ref[ref.end==end].set_index('ticker')
 assert set(ref.rv_sha)=={digest(a)}
 bars=[]
 for nm in NAMES:
  src=repo.parent/'PhD_Vol_trading_gl3v_xgb/moex_discovery/data/dataset_final/01_stocks/candles_10m'/(nm+'.parquet')
  bar=pd.read_parquet(src,columns=['timestamp','open','close'],filters=cond).sort_values('timestamp').reset_index(drop=True)
  assert len(bar)==ref.loc[nm,'rows'] and digest(bar)==ref.loc[nm,'sha256']
  assert bar.timestamp.dt.year.between(2014,year).all() and bar.timestamp.is_unique
  bars.append(bar)
 records=[]
 for nm,bar in zip(NAMES,bars):
  derived=audit(bar)
  assert digest(derived)==ref.loc[nm,'derived_sha']
  z=a[a.ticker==nm]
  np.testing.assert_equal(derived.date.to_numpy(),z.date.to_numpy())
  np.testing.assert_equal(derived.rv.to_numpy(),z.rv.to_numpy())
  records.append((z.date.to_numpy(dtype='datetime64[D]'),bar.timestamp.to_numpy(),bar.close.to_numpy(float),z.rv.to_numpy(float),nm))
 print('PASS inputs',year,len(a),sum(map(len,bars)),flush=True)
 return a,records
def output(tag,rec):
 f=D/f'{tag}789.csv'
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 if f.exists():assert f.read_bytes()==buf
 else:f.write_bytes(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def chosen(z):return z[z[:,0]>0,1:].tolist()
def run():
 seal('SYNTH789.txt')
 assert (D/'TEST789_0.txt').read_text().endswith('OK\n')
 INPUT.clear();past=None;annual=[];files=[];detail=[];decision=[];gate=[]
 for br,year in [('full',2016),('T2019',2018)]:
  a,rec=inputs(year);daily=[matrix(*r) for r in rec]
  if past:
   for (ds,z),r,u in zip(past,rec,daily):
    np.testing.assert_equal(ds,r[0][:len(ds)]);np.testing.assert_equal(z,u[:len(ds)])
  past=[(r[0],z) for r,z in zip(rec,daily)]
  data=np.concatenate(daily);assert len(data)==len(a)
  files.append(dict(branch=br,rows=len(data),sha256=hashlib.sha256(data.tobytes()).hexdigest()))
  for (ds,z),nm in zip(past,NAMES):
   yr=ds.astype('datetime64[Y]').astype(int)+1970
   for y in range(2014,year+1):
    g=z[yr==y];u=g[g[:,0]==1];m=u[:,1]
    annual.append(dict(branch=br,ticker=nm,year=y,days=len(g),ready=len(u),m=sum(m.tolist()),full=sum(m==49),empty=sum(m==0),negative=sum(u[:,3]<0),R=sum(u[:,2].tolist()),C=sum(u[:,3].tolist())))
  for p in [*pd.period_range('2015Q1',f'{year-1}Q4',freq='Q'),pd.Period(year,freq='Y')]:
   cut=np.datetime64(p.start_time,'D');end=np.datetime64(p.end_time,'D')
   tag=dict(branch=br,block=str(p));ready=0;vals=[]
   for (ds,t,x,y,nm),z in zip(rec,daily):
    j=ds.searchsorted(cut);k=t.searchsorted(cut)
    replay=matrix(ds[:j],t[:k],x[:k],y[:j],nm)
    np.testing.assert_equal(replay,z[:j])
    train=chosen(replay);test=chosen(z[(ds>=cut)&(ds<=end)])
    n=len(train);nt=len(test)
    b,(lo,hi,pos,neg),base,cond=fit(train);u=moments(*sums(test))
    active=int(n>=22 and nt>=22 and base[-1]>0 and u[-1]>0 and cond[-1]>0)
    ready+=active
    last=str(ds[:j][replay[:,0]==1][-1]) if n else ''
    var={key:variance(u,nt,w) for key,w in b.items()};vals.append(var)
    for rule,v in b.items():
     detail.append(dict(**tag,ticker=nm,n=n,test=nt,last=last,groups=len(set(r[0] for r in train)),nextgroups=len(set(r[0] for r in test)),active=active,low=float(lo),high=float(hi),pos=pos,neg=neg,rule=rule,weight=float(v),trainvar=float(variance(base,n,v)),testvar=float(var[rule]),gain=float(var['Z']-var[rule])))
   for rule in 'VDM':
    for ref in ('ZH' if rule=='V' else 'ZHV'):
     eff=[v[ref]-v[rule] for v in vals]
     names=sum(t>0 for t in eff);gain=sum(eff)/17
     decision.append(dict(**tag,rule=rule,ref=ref,ready=ready,names=names,gain=float(gain),win=int(ready==17 and names>=9 and gain>0)))
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(D/'source636.csv'),check_exact=True)
 for (br,rule,ref),g in pd.DataFrame(decision).groupby(['branch','rule','ref']):
  def test(a):return int(a[-1] and sum(a[:-1])*4>=3*(len(a)-1))
  w=g.win.to_numpy()
  gate.append(dict(branch=br,rule=rule,ref=ref,wins=sum(w[:-1]),outer=w[-1],passed=test(w),eligible=test(g.ready.to_numpy()==17)))
 for tag,rec in [('files',files),('annual',annual),('detail',detail),('decision',decision),('gate',gate)]:output(tag,rec)
 print('PASS')
if __name__=='__main__':run()
