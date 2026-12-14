"""Shared generated inputs only; no observed archives or strategy calls."""
import math
import pandas as pd
import numpy as np
TICKERS=('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')
DATES=pd.DatetimeIndex([*pd.bdate_range('2015-01-05',periods=5),*pd.bdate_range('2019-01-07',periods=3),pd.Timestamp('2021-12-30')])
SLOTS=(600,610,630,660,670,1060,1100,1110)


def raw(t,sparse=True,hl=True):
    rows=[];dates=[*pd.bdate_range('2014-10-01',periods=60),*DATES];j=TICKERS.index(t)
    for k,d in enumerate(dates):
        if sparse and t=='ALRS' and d==DATES[1]:continue
        for m in SLOTS:
            if t=='NVTK' and d==DATES[7] and m>=1100:continue
            if t=='OGKB' and d==DATES[-1] and m>=1100:continue
            o=100.+j*.3+math.sin(k*.17+m*.001);c=o*(1.+.001*math.sin(k+m))
            rows.append(dict(ticker=t,bar=len(rows),vremya=d+pd.Timedelta(minutes=m),open=o,high=max(o,c)*1.01,low=min(o,c)*.99,close=c,volume=100.+(k+m)%11,div=.001 if m==630 else 0.,zapret_div=t=='MOEX' and d==DATES[5] and m==1100,position=0.))
    f=pd.DataFrame(rows)
    return f if hl else f.drop(columns=['high','low'])


def campaigns(i):
    exit_day=1 if i in (2,3) else 2;exit_min=610 if i in (2,3) else 630
    result=[(0,1100,exit_day,exit_min),(3,1100,4,630),(8,1100,None,None)]
    if i in (2,3):result.insert(1,(2,1100,3,610))
    if i==9:result=result[1:]
    if i==6:result[0]=(1,1100,2,630)
    if i in (10,11):result[0]=(0,670 if i==10 else 660,0,1100);result.insert(1,(5,670 if i==10 else 1100,5 if i==10 else 6,1100 if i==10 else 630))
    return result


def entry_tables(i,frames):
    events=[];decisions=[];orders=[];ledger=[];buy_ids={}
    for t in TICKERS[:3]:
        b=frames[t];times=pd.DatetimeIndex(b.vremya);last_sale=None
        for k,(start,m,end,exit_m) in enumerate(campaigns(i)):
            at=DATES[start]+pd.Timedelta(minutes=m);where=times.get_indexer([at])[0]
            if where<0 or at.normalize()==last_sale:continue
            out=len(b) if end is None else times.searchsorted(DATES[end]+pd.Timedelta(minutes=exit_m));route='day' if m<1070 else 'ready';signal=at if route=='day' else DATES[start]+pd.Timedelta(minutes=1070)
            if route=='day':signal=DATES[start]+pd.Timedelta(minutes=670 if m==670 else 640)
            sid=f'generated:{i}:{t}:{k}';source=int(times.get_indexer([signal-pd.Timedelta(minutes=10)])[0]);assert source>=0
            b.loc[where:out-1,'position']=1.;buy_ids[t,where]=sid
            if out<len(b):last_sale=times[out].normalize()
            events.append(dict(ticker=t,bar=source,source_id=sid,signal_time=signal,signal_start=signal-pd.Timedelta(minutes=10),signal_date=signal.normalize(),reason=route,strategy='S5' if i in (0,2,4,6,8,9) else 'S6'))
            decisions.append(dict(ticker=t,bar=source,source_id=sid,decision_time=signal,selected=True,reason='selected',action='source'));orders.append(dict(ticker=t,bar=source,source_id=sid,open_bar=where,status='filled'))
            for index,x in ((where,1.),(out,0.)):
                if index<len(b):ledger.append(dict(ticker=t,bar=int(index),source_id=sid,timestamp=times[index],old_x=1.-x,x=x,delta_x=2*x-1,fee=.0005,price=float(b.open.iloc[index]),reason='entry' if x else 'cap'))
    for t,d,status in (('MOEX',DATES[5],'div'),('NVTK',DATES[7],'expired'),('OGKB',DATES[-1],'pending')):
        b=frames[t];times=pd.DatetimeIndex(b.vremya);signal=d+pd.Timedelta(minutes=1070);source=times.get_indexer([d+pd.Timedelta(minutes=1060)])[0];sid=f'{i}:{t}:{status}';at=times.searchsorted(d+pd.Timedelta(minutes=1100));found=int(at) if at<len(times) and times[at]<d+pd.Timedelta(minutes=1140) else -1
        events.append(dict(ticker=t,bar=int(source),source_id=sid,signal_time=signal,signal_start=signal-pd.Timedelta(minutes=10),signal_date=d,reason='ready',strategy='S6'))
        decisions.append(dict(ticker=t,bar=int(source),source_id=sid,decision_time=signal,selected=True,reason='selected',action='source'));orders.append(dict(ticker=t,bar=int(source),source_id=sid,open_bar=found,status=status))
    for t in TICKERS[:3]:
        d=DATES[0] if i in (10,11) else DATES[3] if i in (2,3) else DATES[2];b=frames[t];source=int(pd.DatetimeIndex(b.vremya).get_indexer([d+pd.Timedelta(minutes=1060)])[0]);sid=f'{i}:{t}:blocked';signal=d+pd.Timedelta(minutes=1070)
        sold=any(r['ticker']==t and r['x']==0 and r['timestamp'].normalize()==d for r in ledger)
        if b.position.iloc[source]==0 and not sold:continue
        events.append(dict(ticker=t,bar=source,source_id=sid,signal_time=signal,signal_start=signal-pd.Timedelta(minutes=10),signal_date=d,reason='ready',strategy='S6'))
        decisions.append(dict(ticker=t,bar=source,source_id=sid,decision_time=signal,selected=False,reason='blocked',action='source'))
    return dict(events=pd.DataFrame(events),decisions=pd.DataFrame(decisions).astype({'selected':bool}),orders=pd.DataFrame(orders),ledger=pd.DataFrame(ledger)),buy_ids


def witnesses(frames,ids):
    daily=[];trades=[]
    for t,b in frames.items():
        y=b.position.to_numpy(float);x=np.r_[0.,y[:-1]];previous=np.r_[b.open.iloc[0],b.close.to_numpy(float)[:-1]]
        values=[((p*math.log(float(o)/float(c))+(p*.87)*float(d))+q*math.log(float(z)/float(o)))-.0005*abs(q-p) for p,q,o,c,z,d in zip(x,y,b.open,previous,b.close,b['div'])]
        for d,idx in b.groupby(b.vremya.dt.normalize()).groups.items():
            ii=list(idx);daily.append(dict(ticker=t,den=d,net=math.fsum(values[j] for j in ii),eksp=max(abs(x[ii[0]]),sum(abs(y[j]) for j in ii)/len(ii)),vhody=sum(x[j]==0 and y[j]==1 for j in ii),oborot=sum(abs(y[j]-x[j]) for j in ii),komissiya=.0005*sum(abs(y[j]-x[j]) for j in ii)))
        buys=np.flatnonzero((x==0)&(y==1));sales=np.flatnonzero((x==1)&(y==0))
        for n,start in enumerate(buys):
            end=int(sales[n]) if n<len(sales) else len(b);last=min(end,len(b)-1)
            trades.append(dict(ticker=t,vhod=b.vremya.iloc[start],vyhod=b.vremya.iloc[end] if end<len(b) else pd.NaT,rezultat=math.fsum(values[start:last+1]),barov=end-start,ves=1.,cena_vhoda=b.open.iloc[start],cena_vyhoda=b.open.iloc[end] if end<len(b) else np.nan))
    trades=pd.DataFrame(trades);ranked=trades.sort_values(['rezultat','vhod','ticker'],ascending=[False,True,True],kind='stable');n=min(len(ranked),max(1,round(len(ranked)*.05))) if len(ranked) else 0
    return pd.DataFrame(daily),trades,ranked.head(n).copy().reset_index(drop=True)


def books(hl=True,sparse=True):
    result={}
    for i in range(12):
        frames={t:raw(t,sparse,hl) for t in TICKERS};tables,_=entry_tables(i,frames);dni,trades,w5=witnesses(frames,{})
        dates=sorted({d for b in frames.values() for d in b.vremya.dt.normalize() if d.year>=2015})
        if i<4:
            for k in ('decisions','orders','ledger'):
                f=tables[k].copy()
                if 'decision_time' not in f:
                    mapping={r.source_id:r.signal_time for r in tables['events'].itertuples()};f['decision_time']=f.source_id.map(mapping)
                f['route']='NIGHT'
                if k=='orders':f['bar']=f.open_bar
                columns={'decisions':'ticker decision_time route selected reason','orders':'ticker decision_time route status bar','ledger':'ticker decision_time route bar timestamp x fee price reason'}[k].split()
                tables[k]=f[columns]
        tables.update(positions=pd.concat(frames.values(),ignore_index=True),dni=dni,trades=trades,best5_selected=w5,rate=pd.DataFrame(dict(date=dates,rate=.07)))
        result[i]=tables
    return result


def ref():return {f'{n}:{s}':True for n in (124,125,126,128) for s in ('S5','S6')}
