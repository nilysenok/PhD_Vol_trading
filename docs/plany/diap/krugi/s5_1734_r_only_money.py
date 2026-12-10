"""Independent frozen1734 accounting. No engine imports or market I/O."""


def book(b,positions,ticker,commission=.0005):
    import numpy as np
    import pandas as pd
    x=np.asarray(positions,float);old=np.r_[0.,x[:-1]]
    close=b.close.to_numpy(float);op=b.open.to_numpy(float)
    prevclose=np.r_[close[0],close[:-1]]
    div=b['div'].to_numpy(float) if 'div' in b else np.zeros(len(b))
    gap=old*np.log(op/prevclose)
    dividend=old*np.where(old>0,.87,1.)*div
    turnover=np.abs(x-old);fees=commission*turnover
    net=gap+x*np.log(close/op)+dividend-fees
    dates=pd.DatetimeIndex(b.vremya).normalize();rows=[]
    starts=np.r_[0,np.flatnonzero(dates[1:]!=dates[:-1])+1]
    stops=np.r_[starts[1:],len(b)]
    for a,z in zip(starts,stops):
        rows.append(dict(ticker=ticker,den=dates[a],net=float(net[a:z].sum()),
            eksp=max(float(np.abs(x[a:z]).mean()),abs(old[a])),
            vhody=int(((x[a:z]!=0)&(old[a:z]==0)).sum()),
            oborot=float(turnover[a:z].sum()),komissiya=float(fees[a:z].sum())))
    trades=[]
    for a in np.flatnonzero((x!=0)&(old==0)):
        zero=np.flatnonzero(x[a:]==0);end=a+zero[0] if len(zero) else len(b)-1
        trades.append(dict(ticker=ticker,vhod=b.vremya.iloc[a],
            vyhod=b.vremya.iloc[end] if len(zero) else pd.NaT,
            ves=float(abs(x[a])),rezultat=float(net[a:end+1].sum())))
    bars=pd.DataFrame(dict(ticker=ticker,vremya=b.vremya,poz=x,gap=gap,
        dividend=dividend,komissiya=fees,net=net))
    columns=['ticker','vhod','vyhod','ves','rezultat']
    return dict(bars=bars,dni=pd.DataFrame(rows),sdelki=pd.DataFrame(trades,columns=columns))


def weighted_children(bary,paths,size=.74):
    import numpy as np
    import pandas as pd
    if len(paths)!=20:
        raise ValueError('Frozen1734 requires exactly20 child paths')
    weight=size/20;positions={};days=[];trades=[];child_net=child_fees=0.
    for ticker,b in bary.items():
        p=np.zeros(len(b))
        for index,path in enumerate(paths):
            p=p+path[ticker]/20
            child=book(b,path[ticker],ticker)
            child_net+=float(child['dni'].net.sum())*weight
            child_fees+=float(child['dni'].komissiya.sum())*weight
            t=child['sdelki'].copy();t['ves']*=weight;t['rezultat']*=weight;t['component']=index
            trades.append(t)
        positions[ticker]=size*p
        days.append(book(b,positions[ticker],ticker)['dni'])
    dni=pd.concat(days,ignore_index=True);journal=pd.concat(trades,ignore_index=True)
    saving=child_fees-float(dni.komissiya.sum())
    if not np.isclose(float(dni.net.sum())-child_net,saving,rtol=0,atol=1e-9):
        raise AssertionError('Independent child/aggregate netting identity fails')
    return dict(positions=positions,dni=dni,sdelki=journal,
        reconciliation=dict(component_net=child_net,component_fees=child_fees,
            aggregate_net=float(dni.net.sum()),aggregate_fees=float(dni.komissiya.sum()),
            netting_saving=saving))


def without_best(days,trades,window,fraction=.05):
    import pandas as pd
    a,z=map(pd.Timestamp,window)
    eligible=trades[(trades.vhod>=a)&(trades.vhod<z+pd.Timedelta(days=1))]
    n=min(len(eligible),max(1,round(fraction*len(eligible)))) if len(eligible) else 0
    selected=eligible.sort_values(['rezultat','vhod','ticker'],ascending=[False,True,True],kind='stable').head(n)
    result=days.copy()
    for row in selected.itertuples(index=False):
        end=row.vyhod.normalize() if pd.notna(row.vyhod) else days.loc[days.ticker==row.ticker,'den'].max()
        mask=(result.ticker==row.ticker)&(result.den==end)
        assert mask.sum()==1
        result.loc[mask,'net']-=row.rezultat
    return result,n


def irao_trace(market,result):
    """Independent RAW boundary decomposition; never an economic unit claim."""
    import numpy as np
    import pandas as pd
    if 'IRAO' not in market['bary']:
        return dict(status='IRAO unavailable in fixture')
    b=market['bary']['IRAO'];timestamps=pd.DatetimeIndex(b.vremya)
    old=np.flatnonzero(timestamps<pd.Timestamp('2015-01-01'))
    new=np.flatnonzero(timestamps>=pd.Timestamp('2015-01-01'))
    if not len(old) or not len(new):
        return dict(status='boundary unavailable; no no-carry claim')
    left,right=int(old[-1]),int(new[0]);rows=[]
    paths=[('aggregate',result['positions']['IRAO'],1.)]
    paths +=[(str(i),c['answer']['positions']['IRAO'],.74/20) for i,c in enumerate(result['children'])]
    for name,p,weight in paths:
        bars=book(b,p,'IRAO')['bars']
        previous=float(p[right-1]);current=float(p[right])
        rows.append(dict(path=name,old_position=float(p[left]),new_position=current,
            prev_position_at_gap=previous,weight=weight,gap_log=float(np.log(b.open.iloc[right]/b.close.iloc[right-1])),
            raw_gap_contribution=float(bars.gap.iloc[right])*weight,
            fee=float(bars.komissiya.iloc[right])*weight,
            dividend=float(bars.dividend.iloc[right])*weight,
            inherited_series=bool(p[left]!=0 and np.all(p[left:right]!=0))))
    return dict(status='RAW diagnostic only',old_timestamp=str(timestamps[left]),
        new_timestamp=str(timestamps[right]),old_close=float(b.close.iloc[left]),new_open=float(b.open.iloc[right]),
        paths=pd.DataFrame(rows),units='native per-paper net; divide17 for portfolio contribution')


def attach_dividends(b,selected):
    """Own payment-bar and entry-ban mapping, including duplicate coupons."""
    import numpy as np
    import pandas as pd
    if not isinstance(selected,pd.DataFrame) or list(selected.columns)!=['ticker','last_cum','dps']:
        raise ValueError('Explicit selected dividend table is required')
    result=b.copy();dates=pd.DatetimeIndex(b.vremya).normalize();n=len(b)
    ratio=np.zeros(n);ban=np.zeros(n,bool)
    for row in selected.itertuples(index=False):
        g=int(dates.searchsorted(pd.Timestamp(row.last_cum),side='right'))
        if g==0:continue
        ban|=dates==dates[g-1]
        if g<n:
            value=float(row.dps)/float(b.close.iloc[g-1])
            if not 0<value<.5:raise ValueError('Selected dividend ratio outside native contract')
            ratio[g]+=value
    result['div']=ratio;result['zapret_div']=ban
    return result
