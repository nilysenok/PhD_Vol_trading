"""Evaluation-only target-date identity. Never used by the forecast code."""
from decimal import Decimal,localcontext
import pandas as pd
PREC=120

def ell(r):
 assert r>0;return r-1-r.ln()
def parts(frame,forecasts,weights):
 """One fixed evaluation slice; original weights, including incomplete target groups."""
 with localcontext() as ctx:
  ctx.prec=PREC;frame=frame.reset_index(drop=True);result={};groups=frame.groupby('tp',sort=True).indices
  for name,forecast in forecasts.items():
   ratios=[Decimal.from_float(float(y))/f for y,f in zip(frame.rv,forecast)];total=[ell(r) for r in ratios];day=[Decimal(0)]*len(frame);within=day.copy()
   for tp,ix in groups.items():
    W=sum((weights[i] for i in ix),Decimal(0));m=sum((weights[i]*ratios[i] for i in ix),Decimal(0))/W
    for i in ix:day[i]=ell(m);within[i]=ell(ratios[i]/m)
    t=sum((weights[i]*total[i] for i in ix),Decimal(0));d=sum((weights[i]*day[i] for i in ix),Decimal(0));v=sum((weights[i]*within[i] for i in ix),Decimal(0));assert abs(t-d-v)<=Decimal('1e-55')*max(1,abs(t),abs(d),abs(v))
   result[name]=dict(total=total,day=day,within=within)
  return result

def add_mean(result,source,name='Xmean'):
 with localcontext() as ctx:
  ctx.prec=PREC;length=len(result[source[0]]['total']);result[name]={part:[sum((result[s][part][i] for s in source),Decimal(0))/len(source) for i in range(length)] for part in ['total','day','within']}
 return result
