"""K597 pre-score freeze. No tensor exports."""
from run592 import D,P,repo,stream,sha,INPUT
from core594 import *
import pandas as pd
import hashlib,subprocess
card='docs/plany/gibrid/kartochki/K597_krug594.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','54d896f0e:'+card],cwd=D)
assert 'Ran 19 tests' in (D/'TEST594_1.txt').read_text() and '\nOK\n' in (D/'TEST594_1.txt').read_text()
sources=[]
def write(tag,items):
 pd.DataFrame(items).to_csv(D/(tag+'594.csv'),index=False,mode='x')

def candles(y,raw):
 assert y in (2016,2018)
 ref=pd.read_csv(P/'g006/parts/a558/sources.csv');ref=ref[ref.end==f'{y}-12-31'].set_index('ticker')
 cond=[('timestamp','>=',pd.Timestamp(2014,1,1)),('timestamp','<',pd.Timestamp(y+1,1,1))]
 result=[]
 for name in NAMES:
  path=repo.parent/'PhD_Vol_trading_gl3v_xgb/moex_discovery/data/dataset_final/01_stocks/candles_10m'/(name+'.parquet')
  bar=pd.read_parquet(path,columns=['timestamp','open','close'],filters=cond).sort_values('timestamp').reset_index(drop=True)
  digest=hashlib.sha256(pd.util.hash_pandas_object(bar,index=False).to_numpy().tobytes()).hexdigest()
  assert digest==ref.loc[name,'sha256'] and len(bar)==ref.loc[name,'rows']
  t=bar.timestamp.to_numpy()
  d=np.unique(t.astype('datetime64[D]'))
  np.testing.assert_array_equal(d,raw[raw.ticker==name].date.to_numpy(dtype='datetime64[D]'))
  sources.append(dict(year=y,ticker=name,n=len(t),days=len(d),sha=digest))
  result.append((t,bar.close.to_numpy(float)))
 return result

def paths(src,c):
 vals=[];digest=[]
 for t,p in src:
  n=t.searchsorted(c)
  v,x=proxies(t[:n].copy(),p[:n].copy())
  vals.append(v);digest.append(sha(np.column_stack((x,v))))
 return vals,digest

def generate(prefix):
 last=None
 for branch,block,raw,sub,dates,c in stream():
  if last!=branch:
   src=candles(2016 if branch=='full' else 2018,raw)
   last=branch
  def run(when):
   axes=axis(raw.loc[raw.date<pd.Timestamp(when[-1])].copy())
   z,digest=paths(src,c)
   assert all(ds.searchsorted(c)==len(a) for (ds,_),a in zip(axes,z))
   cal=calibrate(axes,z,c)
   return cal,digest,replay(axes,c,when,cal)
  cal,digest,(F,t,bd,cold)=run(dates)
  if prefix:
   for j in (0,-1):
    same,dup,(A,T,b,C)=run(dates[[j]])
    assert dup==digest
    for v,w in zip(same[2:],cal[2:]):np.testing.assert_array_equal(v,w)
    for h in H:np.testing.assert_array_equal(A[h][0],F[h][j])
    np.testing.assert_array_equal(t[j],T[0]);np.testing.assert_array_equal(b[:,0],bd[:,j])
  yield dict(branch=branch,block=block),dates,sub,F,t,bd,cold,cal,digest

def freeze():
 frozen=[];states=[];params=[];lags=[];models=[];repeat={}
 for meta,dates,sub,F,t,bd,cold,cal,digest in generate(True):
  print('freeze',meta,flush=True)
  fits,stats,q,v,roots=cal
  for i,name in enumerate(NAMES):
   key=dict(**meta,ticker=name)
   solve0,a,c,ranks,mats=fits[i]
   params.append(dict(**key,proxy_sha=digest[i],cold=cold[i],alpha=roots[i,0,0],target=roots[i,0,1],res=roots[i,0,2],alphaG=roots[i,1,0],targetG=roots[i,1,1],resG=roots[i,1,2]))
   for label,rr in [('all',a),('cross',c)]:
    for k,item in zip(K,rr):lags.append(dict(**key,kind=label,k=k,**item))
   for j,rule in enumerate(RULES):
    item=dict(**key,rule=rule,q=q[i,j],v=v[i,j])
    if rule in GROUPS:
     ok,x,own=solve0[rule]
     item.update(eligible=ok,rank=ranks[rule],rate=stats[rule][1][i])
     for a1,b1 in zip('GIP',stats[rule][0][i]):
      for a2,b2 in zip('qve',b1):item[a2+a1]=b2
    models.append(item)
    for jday in (0,-1):
     states.append(dict(**key,rule=rule,day=str(dates[jday]),**dict(zip(('l','z','ll','lz','zz'),bd[:,jday,i,j]))))
  for h in H:
   for j,r in enumerate(('B',)+RULES):
    f=sha(F[h][:,:,j])
    assert repeat.setdefault((meta['block'],h,r),f)==f
    frozen.append(dict(**meta,h=h,rule=r,days=len(dates),sha256=f))
 assert len(frozen)==648 and len(repeat)==14*36
 for tag,items in [('freeze',frozen),('input',INPUT),('bars',sources),('states',states),('params',params),('lags',lags),('models',models)]:
  write(tag,items);print(tag,len(items))
 print('PASS 36 physical prefixes, 4 repeated blocks')
if __name__=='__main__':freeze()
