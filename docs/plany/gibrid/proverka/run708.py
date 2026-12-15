from core708 import *
from run592 import D,P,repo,read,INPUT
from core707 import maskgrid
import pandas as pd,subprocess
card='docs/plany/gibrid/kartochki/K711_krug708.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','0bfb7f900:'+card],cwd=D)
def write(tag,entries):
 pd.DataFrame(entries).to_csv(D/(tag+'708.csv'),mode='x',index=False)
BARS=[]
def digest(x):
 return hashlib.sha256(pd.util.hash_pandas_object(x,index=False).to_numpy().tobytes()).hexdigest()
def panel(y):
 assert y in (2016,2018)
 s=read(y)[["ticker","date"]].copy();end=f'{y}-12-31'
 dates=np.unique(s.date.to_numpy(dtype='datetime64[D]'))
 ref=pd.read_csv(P/'g006/parts/a558/sources.csv');ref=ref[ref.end==end].set_index('ticker')
 older=pd.read_csv(P/'deep_530/sources.csv').set_index(['end','ticker'])
 k590=pd.read_csv(D/'early_590_checked/bar_sources.csv').set_index(['end','ticker'])
 inv=pd.read_csv(P/'g006/personal/INPUT_AUDIT.csv').set_index(['source_id','block','ticker'])
 cols=['timestamp','open','high','low','close','volume']
 cond=[('timestamp','>=',pd.Timestamp(2014,1,1)),('timestamp','<',pd.Timestamp(y+1,1,1))]
 for i,name in enumerate(NAMES):
  path=repo.parent/'PhD_Vol_trading_gl3v_xgb/moex_discovery/data/dataset_final/01_stocks/candles_10m'/(name+'.parquet')
  bar=pd.read_parquet(path,columns=cols,filters=cond).sort_values('timestamp').reset_index(drop=True)
  assert bar.timestamp.dt.year.between(2014,y).all() and bar.timestamp.is_unique
  cap=digest(bar[['timestamp','open','close']])
  item=k590.loc[end,name]
  assert cap==ref.loc[name,'sha256']==item.sha256 and len(bar)==ref.loc[name,'rows']==item.rows
  norm=bar.astype({c:'float64' for c in cols[1:]});norm.timestamp=norm.timestamp.astype('datetime64[ns]')
  norm.insert(0,'ticker',name)
  assert digest(norm)==older.loc[(end,name),'sha256'] and len(bar)==older.loc[(end,name),'rows']
  for block,(lo,hi) in dict(A=(2014,2016),B=(2016,2017),C=(2014,2018),D=(2018,2019)).items():
   if hi>y+1:continue
   piece=norm.loc[norm.timestamp.dt.year.between(lo,hi-1)]
   old=inv.loc[('S02',block,name)]
   assert len(piece)==old.rows and digest(piece)==old.sha256_normalized
  BARS.append(dict(year=y,ticker=name,n=len(bar),narrow=cap,norm=digest(norm)))
  own=s.loc[s.ticker==name,'date'].to_numpy(dtype='datetime64[D]')
  t=bar.timestamp.to_numpy()
  o=bar.open.to_numpy(float);c=bar.close.to_numpy(float)
  grid=maskgrid(own,t,o,c)
  j=t.searchsorted(own[:,None]+np.arange(600,1101,10)*np.timedelta64(1,'m'))
  energy=np.full(grid.shape,np.nan)
  energy[grid]=np.log(c[j[grid]]/o[j[grid]])**2
  assert np.isfinite(energy[grid]).all() and not np.isfinite(energy[own==BAD]).any()
  yield own,energy,dates[dates>=np.datetime64('2015-01-01')]
def yearrow(branch,year,name,c,x):
 row=dict(branch=branch,year=year,ticker=name,requests=len(c),**dict(zip('length recorded M N R L U T Z'.split(),c.sum(0))),
  sha256=hashlib.sha256(c.astype('<i4').tobytes()).hexdigest())
 assert not x[c[:,8]==0].any()
 for label,y in zip(SIG,x.T):
  row.update({label+'_sum':fsum(y),label+'_sq':fsum(y*y),label+'_nz':int((abs(y)>1.e-12).sum())})
 return row
def run():
 subprocess.run(['shasum','-a','256','-c','SYNTH708.txt'],cwd=D,check=True)
 assert '\nOK\n' in (D/'TEST708_0.txt').read_text()
 annual=[];rows=[];cc=[];gate=[]
 for branch,y in [('full',2016),('T2019',2018)]:
  cal=[];masks=[];vectors=[]
  periods=[*pd.period_range('2015Q1',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]
  for i,(own,energy,days) in enumerate(panel(y)):
   points=[]
   for b in periods:
    first=np.datetime64(b.start_time,'D');last=np.datetime64(b.end_time,'D')
    points.extend(np.flatnonzero((days>=first)&(days<=last))[[0,-1]])
   c,z=query(own,energy,days,points)
   for year in range(2015,y+1):
    use=(days>=np.datetime64(f'{year}-01-01'))&(days<np.datetime64(f'{year+1}-01-01'))
    annual.append(yearrow(branch,year,NAMES[i],c[use],z[use]))
   cal.append(own);masks.append(c[:,8].astype(bool));vectors.append(z)
   print(branch,NAMES[i],c[:,8].sum(),flush=True)
  ready=np.stack(masks,axis=1)
  for b in periods:
   cut=np.datetime64(b.start_time,'D');last=np.datetime64(b.end_time,'D')
   v=labels(days,[d[d<cut] for d in cal],cut)
   nxt=ready[(days>=cut)&(days<=last)].sum(0)
   for j,h in enumerate(H):
    key=dict(branch=branch,block=str(b),h=h)
    fit=(~np.isnat(v[:,:,j]))&ready[:len(v)]
    pooled=len(np.unique(v[:,:,j][fit]))
    active=(fit.sum(0)>0)&(nxt>0)&(pooled>=22)
    ok={ch:bool(active.all()) for ch in PAIRS}
    if active.all():
     data=[u[:len(v)][fit[:,i]] for i,u in enumerate(vectors)]
     for ch,ref,n,m,cos,names,passed in contrasts(data):
      ok[ch]&=bool(passed)
      cc.append(dict(**key,channel=ch,ref=ref,norm=n,other=m,cosine=cos,remainder=1-cos*cos,names=names,passed=passed))
    for i,name in enumerate(NAMES):
     tt=v[fit[:,i],i,j]
     assert np.all(tt<cut)
     rows.append(dict(**key,ticker=name,pairs=len(tt),dates=len(np.unique(tt)),pooled=pooled,usable=nxt[i],active=int(active[i]),**{k:int(g) for k,g in ok.items()}))
  for h in H:
   for ch in ['active','S','V','A']:
    status=[]
    for b in periods:
     values=[r[ch] for r in rows if r['branch']==branch and r['block']==str(b) and r['h']==h]
     assert len(values)==17
     status.append(int(all(values)))
    n=len(periods)-1;wins=sum(status[:-1])
    gate.append(dict(channel=ch,branch=branch,h=h,n=n,wins=wins,outer=status[-1],passed=int(wins*4>=n*3 and status[-1])))
 for tag,x in [('source',INPUT),('bars',BARS)]:
  ref=(D/(tag+'636.csv'))
  assert hashlib.sha256(ref.read_bytes()).hexdigest()+'  '+ref.name in (D/'SHA636.txt').read_text()
  assert pd.DataFrame(x).to_csv(index=False).encode()==ref.read_bytes()
  print('PASS',tag,len(x))
 assert len(annual)==102 and len(rows)==918 and len(gate)==24
 for tag,x in [('annual',annual),('support',rows),('contrast',cc),('gate',gate)]:write(tag,x)
 print(pd.DataFrame(gate).to_string(index=False))
 print('PASS',len(cc))
if __name__=='__main__':run()
