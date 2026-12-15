from core742 import *
from run711 import D,P,repo,read,INPUT,subprocess,load,seal,hashlib
card='docs/plany/gibrid/kartochki/K745_krug742.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','2a3c5fc6f:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}742.csv'
 t=pd.DataFrame(rec)
 if tag!='decision':
  q=t[t.block.str.startswith(('2014','2015'))].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 if f.exists():assert buf==f.read_bytes()
 else:
  with f.open('xb') as a:a.write(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def process(br,y,raw):
 cut=[pd.Period('2014'),*pd.period_range('2015Q1',f'{y-1}Q4',freq='Q'),pd.Period(str(y))]
 ax=axis(raw)
 for per in cut:
  meta=dict(branch=br,block=str(per))
  outer=str(per)==str(y)
  days=np.unique(raw[(raw.date>=per.start_time)&(raw.date<=per.end_time)].date.to_numpy(dtype='datetime64[D]'))
  mat=morning(ax,days)
  for ix in (0,-1):
   d=days[ix]
   r=[(t[t<d],u[t<d]) for t,u in ax]
   np.testing.assert_equal(mat[[ix]],morning(r,days[[ix]]))
  masks.append(dict(**meta,sha256=hashlib.sha256(mat.tobytes()).hexdigest()))
  for h in H:
   cov,t,i,v,a,q=paths(ax,days,h,mat,raw)
   coverage.extend(dict(**meta,h=h,**rec) for rec in cov)
   tf=t.astype('datetime64[M]').astype(str)
   for name,B in zip('RO',[a[:,1],a[:,0]]):
    E=(22*q>2*B[:,None]).astype(int)
    z=contrast(E)
    for label,x in factors(a).items():
     sel=np.isfinite(x)
     idx=[('all','all',sel)]
     if outer:
      idx.extend(('ticker',nm,sel&(i==j)) for j,nm in enumerate(NAMES))
      idx.extend(('month',f'{y}-{k:02d}',sel&(tf==f'{y}-{k:02d}')) for k in range(1,13))
     for kind,key,group in idx:
      row=moment(t,i,v,x,z,group,label,h)
      moments.append(dict(**meta,h=h,base=name,signal=label,axis=kind,key=key,**row))
def run():
 seal('SYNTH742.txt')
 assert '\nOK\n' in (D/'TEST742_0.txt').read_text()
 for br,y in [('full',2016),('T2019',2018)]:
  raw=read(y)
  if br=='full':prev=raw
  else:pd.testing.assert_frame_equal(prev,raw[raw.date.dt.year<=2016].reset_index(drop=True),check_exact=True)
  process(br,y,raw)
 src=D/'source636.csv'
 assert hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name in (D/'SHA636.txt').read_text()
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(src),check_exact=True)
 decisions=[]
 df=pd.DataFrame(moments)
 for (br,h,sig),q in df[(df.axis=='all')&(df.block!='2014')].groupby(['branch','h','signal']):
  f=q.pivot(index='block',columns='base',values='flag').min(axis=1)
  take=f.index.str.contains('Q')
  out=int(f[~take].iloc[0]);wins=int(f[take].sum())
  decisions.append(dict(branch=br,h=h,signal=sig,wins=wins,outer=out,passed=int(out and 4*wins>=3*take.sum())))
 for name,rec in [('coverage',coverage),('masks',masks),('moments',moments),('decision',decisions)]:output(name,rec)
 print('PASS')
if __name__=='__main__':
 masks=[];coverage=[];moments=[]
 run()
