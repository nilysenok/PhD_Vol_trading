"""Independent bar-to-day accounting, grid checks and immutable monetary witnesses."""
import math
import numpy as np
import pandas as pd
START=pd.Timestamp('2015-01-01');END=pd.Timestamp('2021-12-31');TOL=2e-12
D='i t d present carry exp gn gi b dv u fee net rf xs buy sell'.split()
H='i t d h gn gi b dv u fee net'.split()
MONEY='gn gi b dv u fee net'.split()


def need(ok,message):
    if not ok:raise ValueError(message)


def close(a,b):need(math.isfinite(float(a)) and math.isfinite(float(b)) and abs(float(a)-float(b))<=TOL,'Money witness mismatch')


def stamp(value):
    s=pd.Timestamp(value);need(not pd.isna(s) and s.tzinfo is None and s.microsecond==s.nanosecond==0,'Timestamp schema');return s


def iso(value):return None if value is None or pd.isna(value) else stamp(value).isoformat(timespec='seconds')


def day(value):return stamp(value).strftime('%Y-%m-%d')


def split_books(books):
    need(set(books)==set(range(12)),'Expected twelve books');frames={};grid=None;fields=None;calendar=None;ticker_order=None
    for i,tables in sorted(books.items()):
        try:
            need({'positions','dni','rate','trades','best5_selected','events','decisions','orders','ledger'}<=set(tables),'Missing tables');pieces={}
            p=tables['positions'];tickers=sorted(p.ticker.unique());need(len(tickers)==17,'Expected17 tickers')
            cols=[k for k in ('vremya','open','high','low','close','volume','div') if k in p];need({'vremya','open','close','div','position','bar','ticker'}<=set(p),'Position schema')
            for t,f in p.groupby('ticker',sort=True):
                f=f.sort_values('vremya').reset_index(drop=True).copy();times=pd.DatetimeIndex([stamp(s) for s in f.vremya]);need(times.is_unique and times.is_monotonic_increasing,'Raw order/duplicate')
                need(f.bar.tolist()==list(range(len(f))),'Raw bar IDs');need(f.position.isin([0,1]).all(),'Binary positions');need((f.loc[times<START,'position']==0).all(),'Warmup position')
                prices=f[[k for k in ('open','high','low','close') if k in f]].to_numpy(float);need(np.isfinite(prices).all() and (prices>0).all(),'Invalid price')
                need(np.isfinite(f['div'].to_numpy(float)).all(),'Invalid dividend')
                if 'volume' in f:need(np.isfinite(f.volume.to_numpy(float)).all() and (f.volume>=0).all(),'Invalid volume')
                if {'high','low'}<=set(f):need((f.high>=f[['open','close']].max(axis=1)).all() and (f.low<=f[['open','close']].min(axis=1)).all(),'OHLC geometry')
                need(not (times>=END).any() and not (times<pd.Timestamp('2014-01-01')).any(),'Out of R boundary');pieces[str(t)]=f
            current={t:f[cols] for t,f in pieces.items()};dates=pd.DatetimeIndex(sorted({stamp(s).normalize() for f in pieces.values() for s in f.vremya}))
            if grid is None:grid=current;fields=cols;calendar=dates;ticker_order=tickers
            else:
                need(cols==fields and tickers==ticker_order and dates.equals(calendar),'Grid schema differs')
                for t in pieces:pd.testing.assert_frame_equal(current[t],grid[t],check_exact=True,check_dtype=False)
            rate=tables['rate'];rt=[stamp(s) for s in rate.date]
            need(len(rt)==len(set(rt)) and all(s==s.normalize() and pd.Timestamp('2014-01-01')<=s<END for s in rt),'Rate date boundary/duplicate')
            need(all(math.isfinite(float(x)) for x in rate.rate),'Invalid source rate');frames[i]=pieces
        except BaseException as e:e.book_i=i;raise

    return frames,calendar,ticker_order


def bars(frame):
    rows=[];previous=0.;last_close=None;last_day=None
    for r in frame.itertuples():
        s=stamp(r.vremya);d=s.normalize();y=float(r.position);g=0. if previous==0 else math.log(float(r.open)/last_close)
        gn=g if last_day!=d else 0.;gi=0. if last_day!=d else g;dv=(previous*.87)*float(r.div);body=0. if y==0 else math.log(float(r.close)/float(r.open));u=abs(y-previous);fee=.0005*u
        rows.append(dict(bar=int(r.bar),time=s,date=d,x=previous,y=y,gn=gn,gi=gi,b=body,dv=dv,u=u,fee=fee,net=(((gn+gi)+dv)+body)-fee,
            open=float(r.open),close=float(r.close),low=float(r.low) if hasattr(r,'low') else None,high=float(r.high) if hasattr(r,'high') else None))
        previous=y;last_close=float(r.close);last_day=d
    return rows


def daily(i,tables,frames,calendar):
    dates=[d for d in calendar if START<=d<END];daily={};output=[];hours=[];barsets={}
    for r in tables['dni'].itertuples():
        k=(str(r.ticker),stamp(r.den).normalize());need(k not in daily,'Duplicate dni');daily[k]=r
    ledger_dates={(str(r.ticker),stamp(r.timestamp).normalize()) for r in tables['ledger'].itertuples()}
    rate={stamp(r.date).normalize():float(r.rate) for r in tables['rate'].itertuples()};need(len(rate)==len(tables['rate']),'Duplicate rate')
    for t,frame in sorted(frames.items()):
        bb=barsets[t]=bars(frame);byday={}
        for r in bb:byday.setdefault(r['date'],[]).append(r)
        carry=0.
        for n,d in enumerate(dates):
            observed=byday.get(d,[]);stored=daily.get((t,d));before=observed[0]['x'] if observed else carry;active=bool(observed);sums={k:math.fsum(r[k] for r in observed) for k in MONEY}
            exp=max(abs(before),math.fsum(abs(r['y']) for r in observed)/len(observed)) if active else 0.
            if stored is None:need(not active,'Missing dni')
            else:
                for key,value in [('net',sums['net']),('eksp',exp),('vhody',sum(r['x']==0 and r['y']==1 for r in observed)),('oborot',sums['u']),('komissiya',sums['fee'])]:close(getattr(stored,key),value)
            if not active:need((t,d) not in ledger_dates,'Ledger on absent date')
            net=0. if stored is None else float(stored.net);need(d in rate,'Missing rate');rf=exp*rate[d]*(1 if n==0 else (d-dates[n-1]).days)/365.
            output.append(dict(i=i,t=t,d=day(d),present=int(active),carry=before,exp=exp,**dict(sums,net=net),rf=rf,xs=net-rf,buy=sum(r['x']==0 and r['y']==1 for r in observed),sell=sum(r['x']==1 and r['y']==0 for r in observed)))
            for h in range(4):
                chosen=[r for r in observed if (0 if r['time'].hour<11 else 1 if r['time'].hour<14 else 2 if r['time'].hour<18 else 3)==h]
                if any(r['x'] or r['y'] for r in chosen):hours.append(dict(i=i,t=t,d=day(d),h=h,**{k:math.fsum(r[k] for r in chosen) for k in MONEY}))
            if observed:carry=observed[-1]['y']
    return pd.DataFrame(output,columns=D),pd.DataFrame(hours,columns=H),barsets
