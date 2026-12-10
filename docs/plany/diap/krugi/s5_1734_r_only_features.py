"""Own trading reducers for the closed fixed1734 subset; no native calls."""


def daily_features(b):
    import numpy as np
    import pandas as pd
    dates=pd.DatetimeIndex(b.vremya).normalize()
    g=b.assign(_date=dates).groupby('_date',sort=True)
    d=g.agg(high=('high','max'),low=('low','min'),close=('close','last'),volume=('volume','sum'),n=('close','size'))
    h,l,c=d.high,d.low,d.close;previous=c.shift()
    true_range=pd.concat([h-l,(h-previous).abs(),(l-previous).abs()],axis=1).max(axis=1)
    true_range.iloc[0]=np.nan
    pivot=(h.shift()+l.shift()+c.shift())/3
    d['R2']=pivot+(h.shift()-l.shift())
    d['R3']=h.shift()+2*(pivot-l.shift())
    d['atr']=true_range.rolling(14,min_periods=14).mean().shift()
    d['average_volume']=d.volume.rolling(20,min_periods=20).sum().shift()/d.n.rolling(20,min_periods=20).sum().shift()
    return d.reindex(dates).reset_index(drop=True)


def relative_rows(market):
    import numpy as np
    import pandas as pd
    names=list(market['bumagi']);grid=pd.DatetimeIndex(market['setka'])
    moves=np.full((len(grid),len(names)),np.nan)
    for j,ticker in enumerate(names):
        b=market['bary'][ticker];idx=grid.get_indexer(b.vremya)
        moves[idx[1:],j]=np.diff(np.log(b.close.to_numpy(float)))
    result={};indices={}
    for j,ticker in enumerate(names):
        others=np.delete(moves,j,axis=1);count=(~np.isnan(others)).sum(axis=1)
        average=np.divide(np.nansum(others,axis=1),count,out=np.zeros(len(grid)),where=count>0)
        index=np.cumsum(average);b=market['bary'][ticker]
        result[ticker]=np.log(b.close.to_numpy(float))-index[grid.get_indexer(b.vremya)]
        indices[ticker]=dict(index=index,observed_other_count=count)
    return result,indices


def relative_levels(b,x):
    import pandas as pd
    d=pd.DataFrame({'den':pd.DatetimeIndex(b.vremya).normalize(),'x':x})
    past=d.groupby('den').x.agg(['min','max','last']).shift()
    pivot=(past['max']+past['min']+past['last'])/3
    past['R2']=pivot+(past['max']-past['min'])
    past['R3']=past['max']+2*(pivot-past['min'])
    return past.reindex(d.den).reset_index(drop=True)[['R2','R3']]


def index_change(b,index_bars):
    import numpy as np
    import pandas as pd
    ix=index_bars.sort_index()
    ix=ix[(ix.index.weekday<5)&(ix.index.hour>=10)&(ix.index.hour<=18)]
    times=pd.DatetimeIndex(b.vremya);days=times.normalize()
    result=np.full(len(b),np.nan)
    if ix.empty:return result
    daily=ix.groupby(ix.index.normalize()).last()
    older=daily.index.searchsorted(days,side='left')-1
    at=ix.index.searchsorted(times-pd.Timedelta(minutes=10),side='right')-1
    valid=older>=0;result[valid]=0.
    current=valid&(at>=0)&(ix.index.normalize()[np.maximum(at,0)]==days)
    result[current]=ix.to_numpy()[at[current]]/daily.to_numpy()[older[current]]-1.
    return result


def signals(b,op,relative=None,index_bars=None):
    import numpy as np
    import pandas as pd
    feature=daily_features(b)
    close=b.close.to_numpy(float) if relative is None else np.asarray(relative,float)
    level=feature[op['urovni'][0]].to_numpy() if relative is None else relative_levels(b,close)[op['urovni'][0]].to_numpy()
    previous=np.r_[np.nan,close[:-1]]
    raw=(previous<=level)&(close>level)
    if relative is None:
        raw&=np.isfinite(feature.atr.to_numpy())&(feature.atr.to_numpy()>0)
    minute=pd.DatetimeIndex(b.vremya).hour*60+pd.DatetimeIndex(b.vremya).minute
    lower,upper=[int(s[:2])*60+int(s[3:]) for s in op['okno_vhoda']]
    allowed=(minute>=lower)&(minute<upper)
    allowed&=b.volume.to_numpy()>=op['filtr_obem']*feature.average_volume.to_numpy()
    if index_bars is None:
        raise ValueError('Own1734 filter requires bounded raw index_bars')
    allowed&=100*index_change(b,index_bars)<op['propusk_indeks']['rost_pct']
    return dict(raw=raw,entry=raw&allowed,level=level,features=feature)


def past_admission(net,calendar,settings):
    import numpy as np
    import pandas as pd
    if settings.get('okno_mes') is not None or settings.get('min_mes')!=6 or settings.get('porog')!=0.:
        raise ValueError('Unsupported1734 historical-admission fields')
    width={'mesyac':1,'kvartal':3,'polgoda':6}[settings['shag']]
    dates=pd.DatetimeIndex(calendar);frame=net.reindex(dates).fillna(0.)
    result=pd.DataFrame(False,index=dates,columns=frame.columns);records=[]
    periods=pd.DatetimeIndex([pd.Timestamp(t.year,((t.month-1)//width)*width+1,1) for t in dates])
    for start in periods.unique():
        sums=frame.loc[frame.index<start].sum()
        short=dates[0]>start-pd.DateOffset(months=6)
        accepted=np.ones(len(frame.columns),bool) if short else sums.to_numpy()>0
        result.loc[periods==start]=accepted
        records.extend((start,t,float(s),bool(ok)) for t,s,ok in zip(frame.columns,sums,accepted))
    return result,pd.DataFrame(records,columns=['period_s','ticker','summa','dopushchena'])
