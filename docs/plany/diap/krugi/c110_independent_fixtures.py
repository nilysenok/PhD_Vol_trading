"""Finite generated raw fixtures, never historical market/support/rate readers."""
import numpy as np
import pandas as pd

TICKERS=('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')


def raw_basket(training_dates=258):
    if training_dates not in (42,258):raise ValueError('fixed cold/rich fixture sizes')
    dates=list(pd.bdate_range('2014-01-01',periods=training_dates))
    dates+=list(pd.bdate_range('2015-01-02',periods=9))
    basket={}
    for number,ticker in enumerate(TICKERS):
        rows=[];scale=1.+number*.01;vs=1.+number*.02
        for index,date in enumerate(dates):
            phase=index%3;cycle=index//3;extra=(number%3)*.10+(cycle%5)*.02
            def add(minute,opened,closed,volume,low=None,high=None):
                rows.append(dict(vremya=date+pd.Timedelta(minutes=minute),open=opened*scale,
                    high=(max(opened,closed) if high is None else high)*scale,
                    low=(min(opened,closed) if low is None else low)*scale,
                    close=closed*scale,volume=volume*vs,div=0.,zapret_div=False))
            if phase==0:
                # Two predefined observed volume histories make X4 genuinely nonconstant.
                count=10 if cycle%2==0 else 20
                for minute in range(600,600+10*count,10):add(minute,10.,10.,20.,low=9.,high=11.)
                signal=14.+extra;signal_minute=600+10*count
                add(signal_minute,signal,signal,10.*count)
                add(signal_minute+10,signal,signal+.10,20.)
                add(signal_minute+20,signal+.10,signal+.10,0.)
            elif phase==1:
                # Early raw observations make genuine M3 acceptance/release distinct.
                for minute in (540,550,560,600,610,620,630):add(minute,15.+extra,15.+extra,20.)
            else:
                for minute in range(600,700,10):add(minute,10.,10.,20.,low=9.,high=11.)
        basket[ticker]=pd.DataFrame(rows)
    return basket


def nominal():
    return pd.Series([.07,.075,.08,.095,.105,.10],index=pd.DatetimeIndex([
        '2014-01-01','2014-04-25','2014-07-25','2014-11-05','2014-12-11','2015-01-01'],name='date'),name='toy_nominal')


def markets(training_dates=258):
    from c105_independent_synthetic import rate_markets
    from c107_book import prepare_market_boundary
    full,standard,original,sources=rate_markets(nominal())
    dates=pd.date_range('2014-01-01','2021-12-30')
    for label in ('base','adjusted'):
        steps=sources['rate_'+label+'_nominal']
        sources['rate_'+label+'_calendar']=steps.reindex(steps.index.union(dates)).ffill().reindex(dates)
    basket=raw_basket(training_dates)
    outputs=[]
    for label,template in [('adjusted',full),('adjusted',standard),('base',original)]:
        copy=dict(template,bary={t:x.copy() for t,x in basket.items()},bumagi=list(TICKERS),
            stavka=sources['rate_'+label+'_calendar'].copy())
        copy.pop('setka',None);copy.pop('dni',None)
        copy['c105_rate_evidence']={k:sources[k].copy() for k in ('rate_base_nominal','rate_adjusted_nominal','rate_base_calendar','rate_adjusted_calendar')}
        outputs.append(prepare_market_boundary(copy))
    allraw=pd.concat([raw.assign(ticker=t) for t,raw in basket.items()],ignore_index=True)
    sources['original_raw']=allraw.copy();sources['normalized_raw']=allraw.copy()
    return (*outputs,sources)


def cash_control(full,standard,original):
    """Explicit injected cash boundary; exercises books, never claims public E."""
    from c110_independent_book import assemble,rate_evidence
    from c106_book import input_inventory
    names=('original_unmasked_standard','original_cut_standard','normalized_cut_standard','normalized_cut_fullraw')
    views={}
    for name,market in zip(names,(original,original,standard,full)):
        tables=assemble(market,{t:np.zeros(len(b)) for t,b in market['bary'].items()})
        view=dict(tables=tables,market=market,metadata=dict(input_bar_inventory=input_inventory(market),
            synthetic_reference='injected cash; public E intentionally not exercised'))
        rate_evidence(view);views[name]=view
    return dict(views=views)


def own_callbacks(full,standard,original):
    from c110_independent_book import SourceCache,central_result,CENTRES
    cache=SourceCache()
    callbacks={name:lambda n=name:central_result(full,n,cache,years=range(2015,2022)) for name in CENTRES}
    callbacks.update({f'control_{s}':lambda:cash_control(full,standard,original) for s in ('S5','S6')})
    return callbacks
