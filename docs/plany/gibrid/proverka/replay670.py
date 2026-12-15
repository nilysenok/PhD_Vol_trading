from run669 import *
from core670 import anchors
from math import log,fsum
import core592 as old
import gzip
card='docs/plany/gibrid/kartochki/K673_krug670.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','1709e2efe:'+card],cwd=D)

def load(k):return pd.read_csv(D/(k+'.csv'),float_precision='round_trip',dtype={'block':str})
def xp_fixed(axes,days,p):
 assert list(p.ticker)==list(NAMES)
 q=p.qP.to_numpy();v=p.vP.to_numpy()
 st=np.zeros((5,17));st[2]=1/22;st[4]=v
 obs=[];indices=[];t=[]
 for j,(d,y) in enumerate(axes):
  stop=d.searchsorted(days)
  ix=np.flatnonzero(y[:stop[0]]>0)[:22]
  start=ix[-1]+1
  assert start==p.start.iloc[j] and len(ix)==22
  st[0,j]=log(fsum(y[ix])/22)-1/44
  indices.append(stop-start)
  obs.append(y[start:stop[-1]])
  t.append([old.base(y[:a])[1] for a in stop])
 values=np.full((max(map(len,obs)),17),np.nan)
 for j,row in enumerate(obs):values[:len(row),j]=row
 hist=[st]
 for r in values:hist.append(old.step(hist[-1],q,v,r))
 states=np.stack(hist)[np.asarray(indices).T,:,np.arange(17)].transpose(2,0,1)
 return np.stack([old.forecast(states,v,h) for h in H],axis=2),np.array(t).T

def freeze():
 assert 'Ran 7 tests' in (D/'TEST670_0.txt').read_text() and '\nOK\n' in (D/'TEST670_0.txt').read_text()
 ref=load('freeze669').set_index(['branch','block','h','rule'])
 prev=load('params592');P1=load('params669');g=load('graph669');fx=load('features669').set_index(['branch','block','h'])
 result=[];verify=[]
 with gzip.open(D/'fixed670.gz','xb',compresslevel=3) as out:
  for br,y in [('full',2016),('T2019',2018)]:
   raw=read(y);full=fullpath(raw,np.datetime64(str(y+1)+'-01-01'))
   for blk,rows in g[g.branch==br].groupby('block',sort=False):
    dt=np.unique(rows.s.to_numpy('datetime64[D]'));dates=dt.astype(str)
    assert np.array_equal(rows.s,np.repeat(dates,17)) and np.array_equal(rows.ticker,np.tile(NAMES,len(dt)))
    d,states,n,xx=cutpath(raw,dt,full,False)
    np.testing.assert_array_equal(rows.x,states.ravel())
    B=rows.B.to_numpy().reshape(len(dt),17)
    np.testing.assert_array_equal(B,full[-1][full[0].searchsorted(d),:,1])
    axes=axis(raw[raw.date<pd.Timestamp(dt[-1])])
    prevp=prev[(prev.branch==br)&(prev.block==blk)]
    xp,t=xp_fixed(axes,dt,prevp)
    assert set(np.unique(t))<=({-1,0,1} if "Q" in blk else {0,1})
    for l,h in enumerate(H):
     key=(br,blk,h);x=xx[h];f=xp[:,:,l]
     assert sha(f)==ref.loc[key+('XP',),'sha256'] and sha(x)==fx.loc[key,'sha256']
     T,repl=anchors(xp,B,l)
     cols=[f,t,repl,*np.moveaxis(T,2,0)]
     for j,rule in enumerate(['SR','VR','AR']):
      p=P1[(P1.branch==br)&(P1.block==blk)&(P1.h==h)&(P1.rule==rule)]
      assert list(p.ticker)==list(NAMES)
      if p.days.iloc[0]>=22:
       eligible=(states>=0)&(p.varying.to_numpy()>0)
       z=(x[:,:,6*j]-p.center.to_numpy())/p.scale.iloc[0]
       b=np.where(eligible,z*p.theta.iloc[0],0.)
       action=f/(1+np.clip(b,-.5,.5))
      else:action=f.copy()
      assert np.all(action[B<=0]==f[B<=0])
      assert sha(action)==ref.loc[key+(rule,),'sha256'] and len(dt)==ref.loc[key+(rule,),'days'],(key,rule)
      verify.append((*key,rule,sha(action)))
      cols.append(action)
     tensor=np.stack(cols,axis=2).astype('<f8')
     out.write(tensor.tobytes())
     result.append((*key,len(dt),sha(tensor),sha(f),*[sha(t) for t in cols[3:6]]))
    print(br,blk,len(dt),'PASS',flush=True)
 assert len(verify)==162
 pd.DataFrame(verify,columns='branch block h rule sha256'.split()).to_csv(D/'proof670.csv',index=False,mode='x')
 pd.DataFrame(result,columns='branch block h days all XP TS TV TA'.split()).to_csv(D/'freeze670.csv',index=False,mode='x')
 print('PASS 162 SHA, 54 anchors triples')
if __name__=='__main__':freeze()
