from core719 import *
from run711 import D,repo,P,INPUT,read,axis,subprocess,seal as frozen
from run592 import sha
import core618
card='docs/plany/gibrid/kartochki/K722_krug719.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','e3afb142f:'+card],cwd=D)
def load(p):return pd.read_csv(p,dtype={'block':str,'rule':str,'key':str},float_precision='round_trip')
def write(tag,entries):pd.DataFrame(entries).to_csv(D/(tag+'719.csv'),mode='x',index=False)
def periods(y):return [*pd.period_range('2015Q1',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]
def data(ax):return np.unique(np.concatenate([d[d>=np.datetime64('2015-01-01')] for d,_ in ax]))
def verify(ax,dates,c,now,hist,bank):
 for j in (0,-1):
  p=now[j];short=[(t[t<p],u[t<p]) for t,u in ax]
  clipped=schedule(short,dates,c,now[[j]],hist)
  for tag,(vals,X,_) in clipped.items():
   for a,b in zip(vals,bank[tag][0]):np.testing.assert_equal(a,b)
   np.testing.assert_equal(X,bank[tag][1][[j]])
def count_rows(br,b,bank):
 out=[]
 for (h,ch),(_,x,(entries,pool,active)) in bank.items():
  local=[]
  for row in entries:
   m=row.copy()
   enough=min(pool['origins'],pool['pooled'])>=22 and min(pool[k] for k in ('x0','x1','c0','c1','c2','c3'))>=2
   ok=int(enough and m['positive']>0 and m['usable']>0)
   local.append(ok)
   out.append(dict(branch=br,block=b,h=h,channel=ch,**pool,**m,active=ok))
  assert active==min(local)
 return out
def gate(rows):
 out=[]
 for (br,h,ch),g in pd.DataFrame(rows).groupby(['branch','h','channel']):
  b=g.groupby('block',sort=False).active.min().values
  n=len(b)-1;w=int(sum(b[:-1]));outer=int(b[-1])
  out.append(dict(branch=br,h=h,channel=ch,n=n,wins=w,outer=outer,passed=int(outer and w*4>=3*n)))
 return out
def guard():
 frozen('FREEZE718.txt')
 assert hashlib.sha256((D/'freeze618.csv').read_bytes()).hexdigest()+'  freeze618.csv' in (D/'SHA618.txt').read_text()
 return load(D/'freeze618.csv').set_index(['branch','block','h','rule']).sha256
def pre():
 frozen('SYNTH719.txt')
 assert '\nOK\n' in (D/'TEST719_0.txt').read_text()
 assert (D/'GUARD719.txt').read_text().endswith('PASS 18/18'+chr(10))
 og=guard()
 rows=[];stamps=[]
 for br,y in (('full',2016),('T2019',2018)):
  ax=axis(read(y));dates=data(ax)
  for k,x in run(ax,y,br).items():
   old=load(D/f'{k}718.csv')
   pd.testing.assert_frame_equal(pd.DataFrame(x),old[old.branch==br].reset_index(drop=True),check_dtype=False,check_exact=True)
  hist={h:np.empty((0,17)) for h in H}
  for period in periods(y):
   c=np.datetime64(period.start_time,'D');end=np.datetime64(period.end_time,'D')
   now=dates[(dates>=c)&(dates<=end)]
   bank=schedule(ax,dates,c,now,hist)
   rows.extend(count_rows(br,str(period),bank))
   if period.freqstr.startswith('Q'):
    small=[(d[d<=end],y0[d<=end]) for d,y0 in ax]
    X=core618.signals(small,c,now)[1]
    for j in (0,-1):
     t=now[j];sub=[(d[d<t],y0[d<t]) for d,y0 in small]
     np.testing.assert_equal(core618.signals(sub,c,now[now<=t])[1][-1],X[j])
    for m,h in enumerate(H):
     sig=sha(X[:,:,m]);assert sig==og[br,str(period),h,'XP']
     stamps.append(dict(branch=br,block=str(period),h=h,sha256=sig))
     hist[h]=np.concatenate([hist[h],X[:,:,m]])
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(D/'source636.csv'),check_exact=True)
 tests=gate(rows)
 for tag,x in [('support',rows),('gate',tests)]:
  old=load(D/f'{tag}718.csv')
  keys=['branch','h','channel']+(['block','ticker'] if tag=='support' else [])
  pd.testing.assert_frame_equal(pd.DataFrame(x)[old.columns].set_index(keys).sort_index(),old.set_index(keys).sort_index(),check_exact=True)
 print(pd.DataFrame(tests).to_string(index=False))
 for tag,x in [('support',rows),('gate',tests),('old',stamps)]:write(tag,x)
 print('PASS' if min(t['passed'] for t in tests) else 'STOP')
if __name__=='__main__':pre()
