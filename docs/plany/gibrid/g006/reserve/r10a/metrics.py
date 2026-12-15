"""R10A registered weights, additive total contributions and precision checks."""
from decimal import Decimal,localcontext
import math
import numpy as np
import pandas as pd
from model import TICKERS


def qlike_ratio(z):
    a=math.log(float(z));return math.expm1(a)-a


def weights(frame):
    keep=frame.Y.notna().to_numpy()&np.isfinite(frame.Y.to_numpy(float))&(frame.Y.to_numpy(float)>0)
    w=np.zeros(len(frame))
    for name in TICKERS:
        own=frame.ticker.eq(name).to_numpy()&keep;n=int(own.sum())
        if not n:continue
        w[own]=1/(17*n)
    return w,keep


def risk(frame,rule,w,mask=None):
    idx=np.flatnonzero((w>0)&(np.ones(len(w),bool) if mask is None else mask))
    if not len(idx):return dict(m17=np.nan,day=np.nan,within=np.nan,n=0,status='empty')
    y=frame.Y.to_numpy(float)[idx];f=frame[rule].to_numpy(float)[idx];ww=w[idx];tp=frame.tp.to_numpy()[idx]
    assert np.isfinite(y).all() and (y>0).all() and np.isfinite(f).all() and (f>0).all()
    z=y/f;total=math.fsum(float(a)*qlike_ratio(b) for a,b in zip(ww,z));day=[];within=[]
    for date in np.unique(tp):
        m=tp==date;mass=math.fsum(ww[m])
        if int(m.sum())==1:
            day.append(mass*qlike_ratio(z[m][0]));within.append(0.);continue
        mu=math.fsum(float(a)*float(b) for a,b in zip(ww[m],z[m]))/mass
        day.append(mass*qlike_ratio(mu));within.extend(float(a)*qlike_ratio(float(b)/mu) for a,b in zip(ww[m],z[m]))
    d=math.fsum(day);v=math.fsum(within)
    assert abs(total-d-v)<=1e-14+1e-12*abs(total)
    return dict(m17=total,day=d,within=v,n=len(idx),status='ok')


def decimal_risk(frame,rule,w,mask):
    idx=np.flatnonzero((w>0)&mask)
    # The original block has17 equal paper masses. Reconstruct exact rational weights.
    positive=frame.Y.notna()&frame.Y.gt(0);counts={n:int((frame.ticker.eq(n)&positive).sum()) for n in TICKERS}
    groups={};total=Decimal(0)
    for k in idx:
        row=frame.iloc[k];weight=Decimal(1)/(Decimal(17)*Decimal(counts[row.ticker]));z=Decimal.from_float(float(row.Y))/Decimal.from_float(float(row[rule]))
        total+=weight*(z-z.ln()-1);groups.setdefault(pd.Timestamp(row.tp),[]).append((weight,z))
    day=Decimal(0);within=Decimal(0)
    for items in groups.values():
        if len(items)==1:
            a,z=items[0];day+=a*(z-z.ln()-1);continue
        mass=sum((a for a,b in items),Decimal(0));mu=sum((a*b for a,b in items),Decimal(0))/mass
        day+=mass*(mu-mu.ln()-1)
        within+=sum((a*(b/mu-(b/mu).ln()-1) for a,b in items),Decimal(0))
    return total,day,within


def contrast(frame,rule,control,w,mask=None):
    mask=np.ones(len(frame),bool) if mask is None else np.asarray(mask,bool)
    chosen=(w>0)&mask;idx=np.flatnonzero(chosen)
    if not len(idx):return dict(m17=np.nan,day=np.nan,within=np.nan,n=0,changed=0,idx=0,status='empty',precision=64,sign_m17=0,sign_within=0,precise_m17='',precise_day='',precise_within='')
    a=frame[control].to_numpy(float);b=frame[rule].to_numpy(float);same=a[idx]==b[idx]
    oldidx=frame[control+'_idx'].to_numpy() if control+'_idx' in frame else np.full(len(frame),int(control[1:]))
    newidx=frame[rule+'_idx'].to_numpy() if rule+'_idx' in frame else np.full(len(frame),int(rule[1:]))
    changed=int(sum(abs(math.log(float(b[k])/float(a[k])))>1e-12 for k in idx));swaps=int((oldidx[idx]!=newidx[idx]).sum())
    result=dict(m17=0.,day=0.,within=0.,n=len(idx),changed=changed,idx=swaps,status='ok',precision=64,sign_m17=0,sign_within=0,precise_m17='',precise_day='',precise_within='')
    if same.all():return result
    values=[]
    for k in idx:
        if a[k]==b[k]:values.append(0.);continue
        log=math.log1p((float(b[k])-float(a[k]))/float(a[k]));r=float(frame.Y.iloc[k])/float(a[k])
        values.append(float(w[k])*(-r*math.expm1(-log)-log))
    old=risk(frame,control,w,mask);new=risk(frame,rule,w,mask)
    result.update(m17=math.fsum(values),day=old['day']-new['day'],within=old['within']-new['within'])
    result['sign_m17']=int(np.sign(result['m17']));result['sign_within']=int(np.sign(result['within']))
    multi=bool(frame.iloc[idx].tp.duplicated().any())
    if abs(result['m17'])<=1e-12 or (multi and abs(result['within'])<=1e-12):
        with localcontext() as context:
            context.prec=80;o=decimal_risk(frame,control,w,mask);n=decimal_risk(frame,rule,w,mask);delta=[x-y for x,y in zip(o,n)]
            result.update(precision=80,sign_m17=int(delta[0]>0)-int(delta[0]<0),sign_within=int(delta[2]>0)-int(delta[2]<0),precise_m17=str(delta[0]),precise_day=str(delta[1]),precise_within=str(delta[2]))
    assert abs(result['m17']-result['day']-result['within'])<=1e-14+1e-12*abs(result['m17'])
    return result
