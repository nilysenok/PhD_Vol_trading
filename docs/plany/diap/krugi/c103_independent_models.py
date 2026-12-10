"""Independent causal estimators, strict availability and SVD rank guard."""
import numpy as np
import pandas as pd


def fit_ols(samples,current_hour,signal_time,columns,window=252):
    eligible=(samples.label_end<current_hour)&(samples.label_end<signal_time)
    if 'features_defined' in samples:eligible&=samples.features_defined
    selected=samples.loc[eligible].tail(window)
    n=len(selected);journal={'n':n,'coef':None,'rank':0,'label_end_max':selected.label_end.max()}
    if n<120:return None,journal
    x=np.column_stack([np.ones(n),selected[columns].to_numpy(float)])
    y=selected.y.to_numpy(float)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):return None,journal
    u,s,vt=np.linalg.svd(x,full_matrices=False)
    rank=int((s>s[0]*1e-12).sum());journal['rank']=rank
    if rank<len(columns)+1:return None,journal
    coef=vt.T@((u.T@y)/s)
    if not np.isfinite(coef).all():return None,journal
    journal['coef']=coef.tolist()
    return coef,journal


def bernoulli(experiences,signal_time,window=60):
    completed=[x for x in experiences if x['label_end']<signal_time][-int(window):]
    if len(completed)<30:return None,{'n':len(completed)}
    return (sum(x['win'] for x in completed)+1)/(len(completed)+2),{'n':len(completed)}


def blocks(b,minutes):
    out=[]
    for start,g in b.groupby(b.vremya.dt.floor(f'{minutes}min')):
        if list(g.vremya)!=list(pd.date_range(start,periods=minutes//10,freq='10min')):continue
        v=g.volume.clip(lower=0);q=v.sum();p=(g.high+g.low+g.close)/3
        W=float((p*v).sum()/q) if q>0 else np.nan
        out.append(dict(start=start,end=start+pd.Timedelta(minutes=minutes),bar=int(g.index[-1]),
                        q=float(q),r=float(np.log(g.close.iloc[-1]/g.open.iloc[0])),
                        z=float((g.close.iloc[-1]-W)/W),last_positive=g.volume.iloc[-1]>0,
                        close=float(g.close.iloc[-1]),W=W))
    return pd.DataFrame(out)


def prepare(raw):
    b=raw.copy().reset_index(drop=True);b.vremya=pd.to_datetime(b.vremya)
    b['den']=b.vremya.dt.normalize();b['minute']=b.vremya.dt.hour*60+b.vremya.dt.minute
    v=b.volume.clip(lower=0);p=(b.high+b.low+b.close)/3
    work=b[(b.minute>=600)&(b.minute<1140)&(b.vremya.dt.weekday<5)]
    std=work.groupby('den').agg(high=('high','max'),low=('low','min'),close=('close','last'))
    std['volume']=work.groupby('den').volume.apply(lambda x:x.clip(lower=0).sum())
    h,l,c=std.high,std.low,std.close;tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    if len(tr):tr.iloc[0]=np.nan
    std['atr20']=tr.rolling(20,min_periods=20).mean()
    std['vol20']=std.volume.rolling(20,min_periods=20).median();std['P']=(h+l+c)/3
    std['S1']=2*std.P-h;std['S2']=std.P-h+l
    days=b.groupby('den').agg(close_full=('close','last'));days['previous_close']=days.close_full.shift()
    opening=b[(b.minute<630)&(v>0)].copy()
    opening['pv']=((opening.high+opening.low+opening.close)/3)*opening.volume
    op=opening.groupby('den').agg(n=('volume','size'),vol=('volume','sum'),pv=('pv','sum'))
    days['opening']=(op.pv/op.vol).where(op.n>=2)
    days['N']=np.log(days.opening/days.previous_close);days['D']=np.log(days.close_full/days.opening)
    days['previous_N']=days.N.shift();days['previous_D']=days.D.shift()
    days['phase_defined']=(days.opening.notna()&days.previous_close.notna()).shift(fill_value=False)
    prev=std.index.searchsorted(days.index,side='left')-1
    for key in ['P','S1','S2','atr20','vol20','close']:
        days[key]=[std[key].iloc[j] if j>=0 else np.nan for j in prev]
    hours=blocks(b,60);logs=[]
    if not hours.empty:
        hours['label_end']=pd.NaT;hours['y']=np.nan;hours['v']=np.nan
        hours['volume_ready']=False
        for i,row in hours.iterrows():
            volume=float(np.log(row.q)) if row.q>0 else np.nan
            hours.loc[i,'v']=volume-np.mean(logs[-200:]) if len(logs)>=200 and row.q>0 else np.nan
            hours.loc[i,'volume_ready']=len(logs)>=200 and row.q>0
            if row.q>0:logs.append(volume)
            entry=int(row.bar)+1;exit_=int(b.vremya.searchsorted(row.start+pd.Timedelta(hours=2)))
            valid=entry<len(b) and b.vremya.iloc[entry]==row.end and exit_<len(b)
            hours.loc[i,'label_end']=b.vremya.iloc[exit_] if valid else pd.NaT
            hours.loc[i,'y']=np.log(b.open.iloc[exit_]/b.open.iloc[entry]) if valid else np.nan
    return {'bars':b,'standard':std,'days':days,'hours':hours}


def synthetic_tape(factory,name,hours=350):
    """Physical synthetic OHLCV with analytically known causal OLS labels."""
    times=[]
    for day in pd.bdate_range('2019-11-25',periods=25):times.extend(pd.date_range(day+pd.Timedelta(hours=10),periods=54,freq='10min'))
    prefix=factory(times,volume=np.full(len(times),10.));records=list(prefix.to_dict('records'))
    byday={day:list(g.to_dict('records')) for day,g in prefix.groupby(prefix.vremya.dt.normalize())}
    logs=[np.log(60.)]*225;O=[10.,10.]+[0.]*hours;lastday=None;phase=(0.,0.)
    for j in range(hours):
        start=pd.Timestamp('2020-01-01 01:00')+pd.Timedelta(hours=j);day=start.normalize()
        if day!=lastday:
            previous=sorted(byday)[-1];prior=sorted(byday)[-2];rr=byday[previous]
            opening=[x for x in rr if x['vremya'].hour*60+x['vremya'].minute<630 and x['volume']>0]
            vw=sum((x['high']+x['low']+x['close'])/3*x['volume'] for x in opening)/sum(x['volume'] for x in opening)
            phase=(np.log(vw/byday[prior][-1]['close']),np.log(rr[-1]['close']/vw))
            lastday=day
        r=.001*np.sin(.7*j);q=1000*np.exp(.3*np.sin(.3*j)+.1*np.cos(.11*j))
        v=np.log(q)-np.mean(logs[-200:]);logs.append(np.log(q))
        z=(-.001 if 11<=start.hour<=17 else .001) if name=='S6-1' else .001*np.sin(.13*j)
        last=O[j]*np.exp(r);W=last/(1+z)
        mu=.002+.01*r+.02*r*v if name=='S6-1' else .002+.005*phase[0]-.005*phase[1]+.001*z
        O[j+2]=O[j+1]*np.exp(mu)
        for k in range(6):
            c=last if k==5 else O[j];low=min(O[j],c)-.01*O[j]
            row=dict(vremya=start+pd.Timedelta(minutes=10*k),open=O[j],high=3*W-low-c,low=low,close=c,volume=q/6)
            records.append(row);byday.setdefault(day,[]).append(row)
    return pd.DataFrame(records)
