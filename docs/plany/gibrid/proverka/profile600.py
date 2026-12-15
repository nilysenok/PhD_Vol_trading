"""Independent K603 profile mathematics; no history or implementation imports."""
from math import fsum
import numpy as np,pandas as pd
N=17;MIN=22

def centered(x):
 return x-fsum(x)/len(x)

def correlation(x,y):
 x=np.asarray(x,float);y=np.asarray(y,float)
 if len(x)<MIN:return None,'short'
 if (np.ptp(x,axis=0)==0).any() or (np.ptp(y,axis=0)==0).any():return None,'constant'
 a=x-x[0];b=y-y[0];a-=np.mean(a,axis=0);b-=np.mean(b,axis=0)
 vx=np.sum(a*a,axis=0);vy=np.sum(b*b,axis=0);den=np.sqrt(vx*vy)
 if not np.isfinite(den).all() or (den<=0).any():return None,'variance'
 result=np.sum(a*b,axis=0)/den
 if not np.isfinite(result).all():return None,'nonfinite'
 return result,''


def describe(dates,rv,jump,delete=None):
 dates=pd.DatetimeIndex(dates);rv=np.asarray(rv,float);jump=np.asarray(jump,float)
 assert rv.shape==jump.shape==(len(dates),N) and dates.is_unique and dates.is_monotonic_increasing
 valid=np.isfinite(rv).all(1)&(rv>0).all(1)&np.isfinite(jump).all(1)&(jump>=0).all(1)&(dates!=pd.Timestamp('2015-01-20'))
 base=valid.copy()
 if delete is not None:valid &= dates!=pd.Timestamp(delete)
 log=np.full(rv.shape,np.nan);log[valid]=np.log(rv[valid]);market=np.full_like(log,np.nan)
 for i in np.flatnonzero(valid):
  for j in range(N):market[i,j]=fsum(log[i,k] for k in range(N) if k!=j)/16
 D=log-market;pairs=valid[1:]&valid[:-1]
 obs={'P':(D[1:][pairs],D[:-1][pairs]),'B':(log[valid],market[valid]),'J':(jump[valid],rv[valid])}
 return dict(dates=dates,common=dates[valid],base_common=dates[base],valid=valid,union=len(dates),excluded=len(dates)-int(valid.sum()),obs=obs,rv=rv,jump=jump,log=log,market=market,D=D)


def statistic(obs,signal):
 x,y=obs;n=len(x)
 if n<MIN:return dict(raw=np.full(N,np.nan),c=np.full(N,np.nan),n=n,valid=False,reason='short')
 if signal in ('P','B'):raw,reason=correlation(x,y)
 else:
  den=np.array([fsum(y[:,j]) for j in range(N)]);raw=np.array([fsum(x[:,j]) for j in range(N)])/den if (den>0).all() else None;reason='' if raw is not None else 'denominator'
 if raw is None:return dict(raw=np.full(N,np.nan),c=np.full(N,np.nan),n=n,valid=False,reason=reason)
 return dict(raw=raw,c=centered(raw),n=n,valid=True,reason='')


def actions(past):
 d=past['c'] if past['valid'] else np.zeros(N)
 return np.vstack([np.zeros(N),*[d[(np.arange(N)+j)%N] for j in range(N)]])


def evaluate(past,future):
 act=actions(past)
 if not future['valid']:return dict(mse=np.full(18,np.nan),center=np.nan,worst=np.nan,other=np.nan,gain=np.full(N,np.nan),count=0,passed=False)
 c=future['c'];mse=np.mean(np.square(act-c[None,:]),axis=1);gain=c*c-(c-act[1])**2
 return dict(mse=mse,center=mse[0]-mse[1],worst=float(np.min(mse[2:]-mse[1])),other=float(np.mean(mse[2:])-mse[1]),gain=gain,count=int((gain>1e-10).sum()),passed=bool(past['valid'] and mse[0]-mse[1]>1e-10 and np.min(mse[2:]-mse[1])>1e-10))


def sample(obs,starts):
 n=len(obs[0]);indices=(starts[:,None]+np.arange(22))%n;indices=indices.ravel()[:n]
 return obs[0][indices],obs[1][indices]


def uncertainty(old,new,signal,year):
 a,b=len(old[0]),len(new[0]);rng=np.random.default_rng(600000+year*10+('P','B','J').index(signal))
 if not a or not b:return np.full(999,np.nan),999,np.nan,np.nan
 previous=rng.integers(0,a,size=(999,(a+21)//22));following=rng.integers(0,b,size=(999,(b+21)//22));gains=[]
 for past_starts,future_starts in zip(previous,following):
  past=statistic(sample(old,past_starts),signal);future=statistic(sample(new,future_starts),signal)
  gains.append(evaluate(past,future)['center'] if past['valid'] and future['valid'] else np.nan)
 gains=np.array(gains);bad=int((~np.isfinite(gains)).sum());lo,hi=(np.nan,np.nan) if bad else np.quantile(gains,[.025,.975],method='linear')
 return gains,bad,float(lo),float(hi)


def deleted(block,day):
 valid=block['valid']&(block['dates']!=pd.Timestamp(day));pairs=valid[1:]&valid[:-1]
 return dict(obs={'P':(block['D'][1:][pairs],block['D'][:-1][pairs]),'B':(block['log'][valid],block['market'][valid]),'J':(block['jump'][valid],block['rv'][valid])},valid=valid,common=block['dates'][valid],union=block['union'])
