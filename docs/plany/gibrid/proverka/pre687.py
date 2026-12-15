from core687 import *
from run592 import D,repo,P,read,sha,INPUT,subprocess,pd
import core618 as old
card='docs/plany/gibrid/kartochki/K690_krug687.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','45cc47f31:'+card],cwd=D)
assert 'Ran 5 tests' in (D/'TEST687_0.txt').read_text() and '\nOK\n' in (D/'TEST687_0.txt').read_text()
def frame(k):
 return pd.read_csv(D/(k+'618.csv'),dtype={'block':str},float_precision='round_trip')
def archive():
 saved=frame('freeze').set_index(['branch','block','h','rule']).sha256
 betas=frame('params').set_index(['branch','block','h'])
 found={};first=None
 for branch,y in [('full',2016),('T2019',2018)]:
  raw=read(y)
  if first is None:first=raw
  else:pd.testing.assert_frame_equal(first,raw[raw.date.dt.year<=2016].reset_index(drop=True),check_exact=True)
  raw=raw[raw.date.dt.year<y]
  axes=old.axis(raw);cal=[d for d,_ in axes]
  ds=[];xp=[];t=[]
  for p in pd.period_range('2015Q1',f'{y-1}Q4',freq='Q'):
   edge=np.datetime64(p.start_time,'D')
   part=raw[raw.date<=p.end_time]
   days=np.unique(part[part.date>=p.start_time].date.to_numpy(dtype='datetime64[D]'))
   ax=old.axis(part)
   pack=old.signals(ax,edge,days)
   X=old.features(ax,days,pack,False)[0]
   U=pack[1];T=np.zeros_like(U)
   for k,h in enumerate(H):
    key=branch,str(p),h
    b=betas.loc[key,[f'b{j}' for j in range(6)]].to_numpy(dtype=float)
    T[:,:,k]=U[:,:,k]*np.exp(np.einsum('tni,i->tn',X[:,:,1:,k],b))
    for ch,val in [('T',T[:,:,k]),('XP',U[:,:,k])]:
     sig=sha(val)
     assert sig==saved.loc[key+(ch,)] and found.setdefault((str(p),h,ch),sig)==sig
   ds.append(days);xp.append(U);t.append(T)
  day=np.concatenate(ds);F=np.concatenate(xp);T=np.concatenate(t)
  assert (np.diff(day)>np.timedelta64(0,'D')).all()
  W=inputs(F,T)
  prior=None
  for p in [*pd.period_range('2015Q1',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]:
   edge=np.datetime64(p.start_time,'D')
   row,v,ok=support(day,cal,edge,W)
   n=len(v);short=[d[d<edge] for d in cal]
   physical=inputs(F[:n],T[:n])
   row2,V,Q=support(day[:n],short,edge,physical)
   assert row2==row
   np.testing.assert_equal(v,V);np.testing.assert_equal(ok,Q)
   np.testing.assert_equal(W[:n],physical)
   f=F.copy();f[n:]*=1.5
   np.testing.assert_equal(W[:n],inputs(f,T)[:n])
   if prior is not None:
    mask=~np.isnat(prior)
    np.testing.assert_equal(v[:len(prior)][mask],prior[mask])
   prior=v
   key=dict(branch=branch,block=str(p))
   stamp=dict(**key,s=sha(day[:n].astype('i8')),v=sha(v.astype('i8')),xp=sha(F[:n]),t=sha(T[:n]),w=sha(physical))
   if p.freqstr.startswith('Q'):
    for c in ('s','v','xp','t','w'):assert found.setdefault((str(p),c),stamp[c])==stamp[c]
   yield key,dict(**key,**row),stamp,axes,v,ok,F[:n],physical
def verify(rows):
 df=pd.DataFrame(rows)
 for branch,g in df.groupby('branch'):
  print(branch,g.active.tolist(),g.active.sum())
  assert g.active.iloc[-1] and not g.active.iloc[0] and g.active.iloc[:-1].mean()>=.75
if __name__=='__main__':
 rows=[];stamps=[]
 for key,row,stamp,*_ in archive():rows.append(row);stamps.append(stamp)
 for tag,x in [('support',rows),('signatures',stamps),('source',INPUT)]:pd.DataFrame(x).to_csv(D/(tag+'687.csv'),index=False,mode='x')
 verify(rows)
 print('PASS')
