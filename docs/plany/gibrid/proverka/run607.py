"""K610 independent S01 only, two completed quarters."""
from run592 import D,P,repo,read,sha,INPUT,axis
from core607 import *
import subprocess,pandas as pd
card='docs/plany/gibrid/kartochki/K610_krug607.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','6309e0993:'+card],cwd=D)
assert 'Ran 40 tests' in (D/'TEST607_0.txt').read_text() and '\nOK\n' in (D/'TEST607_0.txt').read_text()
def write(tag,entries):
 pd.DataFrame(entries).to_csv(D/(tag+'607.csv'+('.gz' if tag in ('inputs','dates') else '')),mode='x',index=False)
def blocks(y):
 return [*pd.period_range('2014Q4',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]
import hashlib
def read(y):
 assert y in (2016,2018)
 path=repo.parent/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
 cond=[('date','>=',pd.Timestamp(2014,1,1)),('date','<',pd.Timestamp(y+1,1,1)),('ticker','in',list(NAMES))]
 X=pd.read_parquet(path,columns=['ticker','date','rv','jump','bv'],filters=cond).sort_values(['ticker','date']).reset_index(drop=True)
 ref=pd.read_csv(P/'g006/parts/a558/sources.csv');ref=ref[ref.end==f'{y}-12-31'].set_index('ticker')
 assert set(X.ticker)==set(NAMES) and X.date.dt.year.between(2014,y).all() and not X.duplicated(['ticker','date']).any()
 for name in NAMES:
  frame=X[X.ticker==name]
  value=hashlib.sha256(pd.util.hash_pandas_object(frame,index=False).to_numpy().tobytes()).hexdigest()
  assert value==ref.loc[name,'source_sha']
  INPUT.append(dict(year=y,ticker=name,n=len(frame),sha=value))
 return X[['ticker','date','rv','jump']].copy()
def current(frame,c,dates):
 axes=axis(frame)
 pack=signals(axes,c,dates)
 X,aux=flags(axes,[frame.loc[frame.ticker==n,'jump'].values for n in NAMES],dates)
 return pack,X,aux
def generate(save=False):
 duplicate={};frozen=[];counts=[];inputs=[];params=[];support=[];cells=[]
 for branch,year in [('full',2016),('T2019',2018)]:
  raw=read(year);prior={h:[] for h in H}
  for period in blocks(year):
   c=np.datetime64(period.start_time,'D');end=np.datetime64(period.end_time,'D')
   meta=dict(branch=branch,block=str(period))
   frame=raw[raw.date<=pd.Timestamp(end)]
   block=frame[frame.date>=pd.Timestamp(c)]
   dates=np.unique(block.date.to_numpy(dtype='datetime64[D]'))
   axes=axis(frame)
   pack,X,aux=current(frame[frame.date<pd.Timestamp(dates[-1])],c,dates)
   if save:
    print('block',meta,flush=True)
    for j in (0,-1):
     partial,xcut,acut=current(frame[frame.date<pd.Timestamp(dates[j])].copy(),c,dates[[j]])
     for v0,v1 in zip([*pack,X,aux],[*partial,xcut,acut]):np.testing.assert_array_equal(v0[j],v1[0])
    for j,s in enumerate(dates):
     for i,nm in enumerate(NAMES):
      e,u,m=aux[j,i]
      inputs.append(dict(**meta,day=str(s),ticker=nm,e=str(np.datetime64(int(e),'D')),u=str(np.datetime64(int(u),'D')),mask=m,
                         **dict(zip(['M','J','W','Me','Je','We'],X[j,i].ravel()))))
   if len(prior[1])>0:
    F={}
    for m,h in enumerate(H):
     xp=pack[1][:,:,m];B=pack[2]
     forecasts=np.empty((*B.shape,len(RULES)))
     forecasts[:,:,0]=B;forecasts[:,:,1]=xp
     for i,name in enumerate(NAMES):
      s,v,z,k,w,obs,fj,middle,final,links=[np.concatenate(col) for col in zip(*[p[i] for p in prior[h]])]
      assert (v<c).all() and (s<v).all() and (np.diff(s)>np.timedelta64(0,'D')).all()
      assert (s.astype('datetime64[M]').astype(int)//3==v.astype('datetime64[M]').astype(int)//3).all()
      K=codes(X[:,i]);f=xp[:,i]
      key=dict(**meta,h=h,ticker=name)
      assert (s<=w).all() and (w<v).all()
      for j,channel in enumerate('IMB'):
       model=estimate(z,feature(k,channel),middle,final,channel,links)
       fhat,active=issue(f,K,channel,model)
       forecasts[:,i,2+j*8:10+j*8]=fhat
       if save:
        stat,cell,factors=model
        keep=(middle>=0)&(links[:,1]>=12)
        for row in cell:
         coef=factors[row['x']]
         params.append(dict(**key,last=str(v[keep][-1]) if keep.any() else None,lasts=str(s[keep][-1]) if keep.any() else None,signal=channel,**stat,**row,
              **dict(zip(list('RAPQCDZ'),coef))))
        for idx,r in enumerate('RAPQCDZE'):
         diff=abs(fhat[:,idx]-f)>1.e-14+1.e-10*abs(f)
         counts.append(dict(**key,rule=channel+r,changed=diff.sum(),missing=(K[:,0]<0).sum(),no_table=((K[:,0]>=0)&~active).sum(),active=active.sum()))
     F[h]=forecasts
     for j,rule in enumerate(RULES):
      f=F[h][:,:,j];digest=sha(f)
      assert duplicate.setdefault((meta['block'],h,rule),digest)==digest
      frozen.append(dict(**meta,h=h,rule=rule,days=len(dates),sha256=digest))
    if save:
     pd.DataFrame(frozen[-78:]).to_csv(D/'freeze607.csv',index=False,header=len(frozen)==78,mode='x' if len(frozen)==78 else 'a')
    yield meta,dates,block,axes,pack,F
   if period.freqstr.startswith('Q'):
    pastaxis=axis(frame[frame.date<pd.Timestamp(dates[-1])])
    mid=midpoint(pastaxis,c,dates)
    if save:
     for j in (0,-1):
      truncated=axis(frame[frame.date<pd.Timestamp(dates[j])].copy())
      np.testing.assert_array_equal(mid[j],midpoint(truncated,c,dates[[j]])[0])
    for h in H:
     data=aligned(outcomes(axes,dates,pack,X,h,mid));prior[h].append(data)
     if save:
      for i,(s,v,z,k,w,obs,fj,middle,final,links) in enumerate(data):
       for j,day in enumerate(v):
        support.append(dict(**meta,h=h,v=str(day),ticker=NAMES[i],s=str(s[j]),z=z[j],k=k[j],w=str(w[j]),y=obs[j],f=fj[j],H=middle[j],D=final[j],**dict(zip(['mask','peers','hits','ends','both'],links[j]))))
 assert len(frozen)==1404 and len(duplicate)==14*78
 if save:
  for tag,val in [('inputs',inputs),('counts',counts),('params',params),('source',INPUT),('dates',support)]:write(tag,val);print(tag,len(val))
  print('PASS 1404 SHA and 40 physically truncated S01 prefixes')
if __name__=='__main__':
 for _ in generate(True):pass
