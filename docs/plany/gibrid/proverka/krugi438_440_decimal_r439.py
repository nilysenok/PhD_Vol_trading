"""Independent K442R: Decimal60 QLIKE, personal log evidence, then float a."""
from decimal import Decimal,localcontext
import numpy as np
import pandas as pd

def confirmation(p,forecast,history_mask=None,precision=60):
 assert precision>=50 and not p.duplicated(['ticker','tp']).any()
 values=np.asarray(forecast,float);assert len(values)==len(p)
 raw=p[['rv','H152_P22']].to_numpy(float)
 assert np.isfinite(raw).all() and (raw>0).all() and np.isfinite(values).all() and (values>0).all()
 enabled=np.ones(len(p),dtype=bool) if history_mask is None else np.asarray(history_mask,bool)
 alpha=np.zeros(len(p));Lfloat=np.zeros(len(p));one=Decimal(1);zero=Decimal(0)
 with localcontext() as ctx:
  ctx.prec=precision
  for ticker,ix in p.groupby('ticker',sort=False).indices.items():
   hist=ix[enabled[ix]];hist=hist[np.argsort(p.tp.to_numpy()[hist],kind='stable')]
   prefix=[zero];total=zero
   for i in hist:
    rv=Decimal.from_float(float(raw[i,0]));f0=Decimal.from_float(float(raw[i,1]));f1=Decimal.from_float(float(values[i]))
    z0=rv/f0;z1=rv/f1
    delta=(z0-z0.ln()-one)-(z1-z1.ln()-one)
    v=delta/(one+abs(delta));total+=(one+v).ln();prefix.append(total)
   dates=p.tp.to_numpy()[hist];positions=np.searchsorted(dates,p.date.to_numpy()[ix],side='left')
   for pos in np.unique(positions):
    L=prefix[pos];a=zero if L<=zero else one-(-L).exp()
    where=ix[positions==pos];alpha[where]=float(a);Lfloat[where]=float(L)
 assert np.isfinite(alpha).all() and ((alpha>=0)&(alpha<=1)).all()
 return alpha,Lfloat
