from core750 import *
from run711 import D,P,repo,read,INPUT,subprocess,load,seal,hashlib
card='docs/plany/gibrid/kartochki/K753_krug750.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','3e4488ef6:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}750.csv'
 t=pd.DataFrame(rec)
 if tag!='gate':
  q=t[t.block.str.startswith(('2014','2015'))].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 if f.exists():assert buf==f.read_bytes()
 else:
  with f.open('xb') as a:a.write(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def digest(m):return hashlib.sha256(m.astype('<i8',copy=False).tobytes()).hexdigest()
def process(br,y,raw):
 cut=[pd.Period('2014'),*pd.period_range('2015Q1',f'{y-1}Q4',freq='Q'),pd.Period(str(y))]
 ax=axis(raw)
 train={(h,k):[[] for _ in NAMES] for h in H for k in 'RO'}
 for per in cut:
  meta=dict(branch=br,block=str(per))
  days=np.unique(raw[(raw.date>=per.start_time)&(raw.date<=per.end_time)].date.to_numpy(dtype='datetime64[D]'))
  mat=morning(ax,days);daily=market(mat)
  assert digest(mat)==masks.at[(br,str(per)),'sha256']
  markets.append(dict(**meta,days=len(days),min_ready=daily[:,0].min(),max_ready=daily[:,0].max(),sets=len(set(daily[:,1])),sha256=digest(daily)))
  for ix in (0,-1):
   d=days[ix]
   r=[(t[t<d],u[t<d]) for t,u in ax]
   np.testing.assert_equal(mat[[ix]],morning(r,days[[ix]]))
  for h in H:
   cov,t,i,v,a,q=paths(ax,days,h,mat,raw)
   key=(br,str(per),h)
   pd.testing.assert_frame_equal(pd.DataFrame(cov),coverage.loc[[key]].reset_index(drop=True),check_exact=True,check_like=True)
   j=days.searchsorted(t)
   for base,k in zip('RO',(1,0)):
    sub=dict(**meta,h=h,base=base)
    store=train[h,base]
    if str(per)!='2014':
     tags=np.stack([tally(old,mat[:,idx,k],daily[:,2],np.datetime64(per.start_time,'D')) for idx,old in enumerate(store)],1)
     sig.append(dict(**sub,sha256=digest(tags)))
     details=[summarize(tags[:,idx],(mat[:,idx,k]>0)&(daily[:,2]>0)) for idx in range(17)]
     overall=combine(details)
     for nm,row in zip([*NAMES,'all'],[*details,overall]):support.append(dict(**sub,ticker=nm,**row))
     ok=min(z['l5'] for z in details)>0 and min(overall[a0+'_days'] for a0 in ['AD','AM','DM'])>0
     flags0.append(dict(**sub,ok=int(ok)))
    if str(per)!=str(y):
     for jj,ii,end,old,qty in zip(j,i,v,a[:,k],q[:,-1]):
      m=daily[jj,-1]
      if m>0:store[ii].append((end,int(qty),int(old),int(m)))
def run():
 global coverage,masks
 seal('SYNTH750.txt');seal('FREEZE742.txt')
 assert '\nOK\n' in (D/'TEST750_0.txt').read_text()
 masks=load(D/'masks742.csv').set_index(['branch','block'])
 coverage=load(D/'coverage742.csv').set_index(['branch','block','h'])
 INPUT.clear()
 for br,y in [('full',2016),('T2019',2018)]:
  raw=read(y)
  if br=='full':prev=raw
  else:pd.testing.assert_frame_equal(prev,raw[raw.date.dt.year<=2016].reset_index(drop=True),check_exact=True)
  process(br,y,raw)
 src=D/'source636.csv'
 assert hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name in (D/'SHA636.txt').read_text()
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(src),check_exact=True)
 gate=[]
 for (br,h,b),z in pd.DataFrame(flags0).groupby(['branch','h','base']):
  w=z.ok.iloc[:-1].sum();o=z.ok.iloc[-1]
  gate.append(dict(branch=br,h=h,base=b,wins=w,outer=o,passed=int(4*w>=3*(len(z)-1) and o)))
 for tag,data in [('market',markets),('support',support),('signatures',sig),('gate',gate)]:output(tag,data)
 print('PASS')
if __name__=='__main__':
 markets=[];sig=[];support=[];flags0=[]
 run()
