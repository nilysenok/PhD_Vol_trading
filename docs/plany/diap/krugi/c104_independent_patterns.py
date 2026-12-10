"""Independent C104 prior-day context, causal extrema and finite reducers."""
import numpy as np
import pandas as pd


def prepare(raw):
    b=raw.copy().reset_index(drop=True);b['vremya']=pd.to_datetime(b.vremya)
    b['den']=b.vremya.dt.normalize();b['minute']=b.vremya.dt.hour*60+b.vremya.dt.minute
    b['vplus']=b.volume.clip(lower=0);b['typical']=(b.high+b.low+b.close)/3;b['decision_time']=b.vremya+pd.Timedelta(minutes=10)
    mask=(b.minute>=600)&(b.minute<1140)&(b.vremya.dt.weekday<5)
    work=b[mask];d=work.groupby('den').agg(high=('high','max'),low=('low','min'),close=('close','last'),volume=('vplus','sum'))
    h,l,c=d.high,d.low,d.close;tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    if len(tr):tr.iloc[0]=np.nan
    d['atr20']=tr.rolling(20,min_periods=20).mean();d['vol20']=d.volume.rolling(20,min_periods=20).median()
    d['P']=(h+l+c)/3;d['R1']=2*d.P-l;d['S1']=2*d.P-h;d['R2']=d.P+h-l
    dates=pd.DatetimeIndex(b.den.unique());indices=d.index.searchsorted(dates,side='left')-1;days=pd.DataFrame(index=dates)
    for key in ['P','R1','S1','R2','atr20','vol20','close']:days[key]=[d[key].iloc[j] if j>=0 else np.nan for j in indices]
    q=b.vplus.groupby(b.den).cumsum();pv=(b.vplus*b.typical).groupby(b.den).cumsum()
    return dict(bars=b,days=days,standard=d,standard_mask=mask.to_numpy(),vwap=(pv/q.where(q>0)).to_numpy())


def extrema(b,m=1,standard=False):
    out=[];t=b.vremya.to_numpy();c=b.close.to_numpy();v=b.volume.to_numpy()
    for k in range(2*m,len(b)):
        left=k-2*m;j=k-m;part=np.arange(left,k+1)
        if b.den.iloc[left]!=b.den.iloc[k] or not np.all(v[part]>0):continue
        if np.any(np.diff(t[part])!=np.timedelta64(10,'m')):continue
        if standard and not all((b.minute.iloc[i]>=600 and b.minute.iloc[i]<1140 and b.vremya.iloc[i].weekday()<5) for i in part):continue
        others=np.r_[c[left:j],c[j+1:k+1]]
        kind='low' if all(c[j]<others) else 'high' if all(c[j]>others) else None
        if kind:out.append(dict(kind=kind,center_bar=j,confirmation_bar=k,value=float(c[j])))
    return out


def update(sequence,item):
    if not sequence or sequence[-1]['kind']!=item['kind']:sequence.append(dict(item))
    elif (item['kind']=='low' and item['value']<sequence[-1]['value']) or (item['kind']=='high' and item['value']>sequence[-1]['value']):sequence[-1]=dict(item)


def ready(day):return np.isfinite(day.atr20) and day.atr20>0 and np.isfinite(day.vol20) and day.vol20>0


def pnf(b,groups,days,r):
    events=[];journal=[]
    for day,indices in groups:
        d=days.loc[day]
        if day.weekday()>=5 or not ready(d):continue
        first=None;direction=0;extreme=None;last=None;seen=False
        for i in indices:
            if not 600<=b.minute.iloc[i]<1140 or b.volume.iloc[i]<=0:continue
            cell=int(np.floor((b.close.iloc[i]-d.P)/(.25*d.atr20)));down=False
            if first is None:first=cell
            elif direction==0:
                if cell>first:direction=1;extreme=cell
                elif cell<first:direction=-1;extreme=cell
            elif direction>0:
                if cell>extreme:extreme=cell
                elif cell<=extreme-r:last=extreme;direction=-1;extreme=cell;down=True
            else:
                if cell<extreme:extreme=cell
                elif cell>=extreme+r:direction=1;extreme=cell
            journal.append(dict(bar=i,reversal_down=down))
            if not seen and direction==1 and last is not None and extreme>last and b.close.iloc[i]>d.R1:
                events.append((i,d.S1));seen=True
    return events,journal


def blocks(b,indices,q):
    out=[];total=signed=0.;last=None;sign=0
    for i in indices:
        if b.volume.iloc[i]<=0:continue
        c=b.close.iloc[i];v=b.volume.iloc[i]
        if last is not None and c!=last:sign=1 if c>last else -1
        last=c;total+=v;signed+=sign*v
        if total>=q:out.append(dict(bar=i,I=signed/total));total=signed=0.
    return out
