from core728 import *
from run726 import D,P,repo,read,INPUT
from run726 import load,axis,pd,periods,hashlib,gzip,subprocess,frozen
from run592 import sha
card='docs/plany/gibrid/kartochki/K731_krug728.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','1b356914f:'+card],cwd=D)
def source(y,br):
 path=P/f'g006/cache/K621_S01_{y}_29989b4404d294aeac5952d90bf528e9a2a3a05c6963538fec526ed7500f6fd7.gz'
 target={2016:'be3a9684fd916d7ee6dfc7a619d4ea5d0434dfebc97533fce521147df088c30f',2018:'424191585096022da89f6eb58d72c9955e2bb65b2835832e455647e7f41d1ce9'}[y]
 with gzip.open(path,'rb') as f:raw=f.read()
 assert hashlib.sha256(raw).hexdigest()==target
 data=pd.read_csv(P/'early_618/ledger.csv',usecols=['branch','block','h','rule','days','sha256'],dtype={'block':str})
 pos=0;bank={};n=0
 for r in data[(data.branch==br)&data.rule.isin(['B','XP','T','P','OR'])].itertuples():
  end=pos+r.days*17*8
  assert hashlib.sha256(raw[pos:end]).hexdigest()==r.sha256
  bank[r.block,r.h,r.rule]=np.frombuffer(raw[pos:end],dtype='<f8').reshape(r.days,17)
  pos=end;n+=1
 assert pos==len(raw) and len(bank)==15*len(periods(y))
 print('archive',br,n,len(bank),target,flush=True)
 raw=read(y)
 a=axis(raw)
 days=np.unique(np.concatenate([t[t>=np.datetime64('2015-01-01')] for t,v in a]))
 seq=[]
 for period in periods(y):
  d=days[(days>=np.datetime64(period.start_time,'D'))&(days<=np.datetime64(period.end_time,'D'))]
  F={h:np.stack([bank[str(period),h,r] for r in RULES[:5]],axis=2) for h in H}
  assert all(len(d)==len(f) for f in F.values())
  seq.append((str(period),d,F))
 return a,seq,raw
def write(tag,entries):pd.DataFrame(entries).to_csv(D/(tag+'728.csv'),index=False,mode='x')
def archive():
 frozen('SYNTH728.txt')
 assert '\nOK\n' in (D/'TEST728_1.txt').read_text()
 path=P/'early_592/params.csv'
 assert hashlib.sha256(path.read_bytes()).hexdigest()=='c8a10cdd5ca888e238977e98e319dd30eb41708a410c341473fe4c385e8d5a0a'
 cols=['branch','block','ticker','start','qP','vP']
 tab=pd.read_csv(path,usecols=cols,dtype={'block':str},float_precision='round_trip').set_index(cols[:3]).sort_index()
 prev=load(D/'params592.csv').set_index(cols[:3]).sort_index()
 pd.testing.assert_frame_equal(tab[cols[3:]],prev[cols[3:]],rtol=1.e-9,atol=1.e-9)
 INPUT.clear()
 for br,year in [('full',2016),('T2019',2018)]:
  axis0,blocks,raw=source(year,br)
  for b,days,parent in blocks:
   a=tab.loc[br,b].loc[list(NAMES)]
   args=a.qP.to_numpy(),a.vP.to_numpy(),a.start.to_numpy()
   cut=days[-1]
   axes=[(ds[ds<=cut],y[ds<=cut]) for ds,y in axis0]
   z=prior(axes,days,*args)
   for j,h in enumerate(H):
    xp=z[0][:,:,j];ref=parent[h][:,:,1]
    np.testing.assert_allclose(xp,ref,rtol=1.e-9,atol=1.e-9)
    np.testing.assert_allclose(np.log(xp),np.log(ref),rtol=0.,atol=1.e-9)
   cuts=[]
   for ix in [0,-1]:
    pivot=days[ix]
    clipped=[(ds[ds<pivot],y[ds<pivot]) for ds,y in axes]
    alt=prior(clipped,days[[ix]],*args)
    for x,x0 in zip(alt[:6],z[:6]):np.testing.assert_equal(x,x0[[ix]])
    for x,x0 in zip(alt[6][:5],z[6][:5]):np.testing.assert_equal(x,x0[[ix]])
    cuts.append((ix,alt))
   yield dict(branch=br,block=b),days,z,parent,cuts,axes,raw
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(D/'source636.csv'),check_exact=True)
def coverage(meta,days,z,h):
 xp,d,ready,V,r,C,_=z
 c=C[:,:,H.index(h)]
 active=ready&(V>0)&(abs(c)>1.e-10)
 pool=len(np.unique(d[active]))
 rows=[]
 for i,name in enumerate(NAMES):
  sel=active[:,i];u=c[sel,i]
  rows.append(dict(**meta,h=h,ticker=name,requests=len(days),active=len(u),dates=len(np.unique(d[sel,i])),pool=pool,minimum=u.min() if len(u) else None,maximum=u.max() if len(u) else None))
 return rows,int(min(v['dates'] for v in rows)>=2 and pool>=22)
def run():
 log=[];rows=[];steps={}
 for meta,days,z,parent,cuts,axes,raw in archive():
  for j,h in enumerate(H):
   entries,ok=coverage(meta,days,z,h)
   steps.setdefault((meta['branch'],h),[]).append(ok)
   rows+=entries
   x=z[0][:,:,j];a=parent[h][:,:,1]
   log.append(dict(**meta,h=h,sha=sha(x),old=sha(a),diff=abs(x-a).max(),logdiff=abs(np.log(x)-np.log(a)).max()))
 gate=[]
 for (br,h),s in steps.items():
  n=len(s)-1;w=sum(s[:-1]);out=s[-1]
  gate.append(dict(branch=br,h=h,n=n,wins=w,outer=out,passed=int(w*4>=n*3 and out)))
 assert len(log)==54 and len(rows)==918
 for key,vals in [('support',rows),('gate',gate),('replay',log)]:write(key,vals)
 print(pd.DataFrame(gate))
 print(pd.DataFrame(log)[['diff','logdiff']].max())
 print('PASS' if min(t['passed'] for t in gate) else 'STOP')
if __name__=='__main__':run()
