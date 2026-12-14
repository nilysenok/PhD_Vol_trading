"""Пары на исходной оси, готовые блоки и независимое воспроизведение профиля."""
from hashlib import sha256
import pandas as pd
from decimal import Decimal,localcontext
from math import prod
import numpy as np
from early import (CARD,TICKERS,BOUNDS,market,other,log,shift,day_panel,fit,indices,point,stats)
from inputs import values,bars,support

FIELDS=pd.read_csv(CARD/'FIELD_SPEC.csv')
assert len(FIELDS)==26 and FIELDS.field.is_unique


def audit(x,block,ticker,src):
    y=x.copy()
    key='date' if src=='S01' else 'timestamp'
    y['ticker']=y.ticker.astype(str)
    y[key]=y[key].astype('datetime64[ns]')
    for c in y.columns.difference(['ticker',key]):
        y[c]=y[c].astype(float)
    fingerprint=pd.util.hash_pandas_object(y,index=False)
    return dict(block=block,source_id=src,ticker=ticker,rows=len(x),
                min_date=str(y[key].min()),max_date=str(y[key].max()),
                sha256_normalized=sha256(bytes(fingerprint.to_numpy())).hexdigest())


def daily(x):
    rv,j,r=x.rv.to_numpy(float),x.jump.to_numpy(float),x.rsv_neg.to_numpy(float)
    ok=np.isfinite(rv)&(rv>=0)
    assert np.all(np.isfinite(j[ok])&(j[ok]>=0)&(j[ok]<=rv[ok]))
    pos=ok&(rv>0)
    base=np.where(pos,rv,np.nan)
    lr=log(base)
    out=pd.DataFrame(dict(date=x.date.to_numpy(),rv=np.where(ok,rv,np.nan),logrv=lr,
        jump_positive=np.where(ok,j>0,np.nan),jump_half=np.where(pos,2*j>=rv,np.nan),
        jump_positive_size=np.where(pos&(j>0),j,np.nan),jump_share=j/base,
        rsvneg_share=np.where(np.isfinite(r),r,np.nan)/base))
    for k in [1,5,22,63]:
        out['lag'+str(k)]=np.where(pos,shift(lr,k),np.nan)
    return out


def intraday(x):
    t=x.set_index('timestamp').between_time('10:00','18:20')
    assert np.isfinite(t[['open','close','high','low','volume']]).all().all()
    assert ((t.low>0)&(t.low<=t.open)&(t.low<=t.close)&(t.high>=t.open)&(t.high>=t.close)&(t.volume>=0)).all()
    index=t.index.normalize()
    clock=t.index.hour*60+t.index.minute
    d=pd.DataFrame(dict(bars=t.groupby(index).size()))
    d['usable']=d.bars>=24
    for name,start in [('open',600),('close',1050)]:
        slot=(clock>=start)&(clock<start+60)
        d[name+'_complete']=pd.Series(slot,index=index).groupby(level=0).sum().eq(6)
    y=day_panel(x).set_index('date').drop(columns=['raw_r','bars'])
    y=y.rename(columns={'hhi':'turnover_hhi','sum_r':'window_body','open_u':'open_turnover_share',
              'close_u':'close_turnover_share','open_r':'open_energy_share','close_r':'close_energy_share'})
    for day in y.index[y.window_body.abs().le(1.e-10)]:
        q=t.loc[index==day]
        def product(col):
            ratios=[float(a).as_integer_ratio() for a in col]
            return prod(v for v,_ in ratios),prod(v for _,v in ratios)
        a,b=product(q.close)
        c,dn=product(q.open)
        numerator,denominator=a*dn,b*c
        with localcontext() as ctx:
            ctx.prec=120
            v=(Decimal(numerator)/Decimal(denominator)).ln()
        y.loc[day,'window_body']=float(v)
        assert np.sign(float(v))==int(numerator>denominator)-int(numerator<denominator)
    y['window_negative']=(y.window_body<0).astype(float)
    d['turnover_valid']=d.usable & (t.volume.groupby(index).sum()>0)
    d['energy_valid']=d.usable & ((t.close!=t.open).groupby(index).any())
    return d.join(y).rename_axis('date').reset_index()


def profile(which,ticker,block,d,idx):
    reg={}
    for s in FIELDS.loc[FIELDS.support==which].itertuples():
        x=d[s.primitive].to_numpy(dtype=float)
        if s.min_n==126:
            if s.primitive not in reg:
                reg[s.primitive]=fit(x,d.logrv,idx)
            results=reg[s.primitive]
            n=results[0]
            series=results[{'intercept':1,'slope':2,'correlation':3,'half_life':4}[s.statistic]]
        else:
            assert s.min_n==22
            n,series=point(x,idx,s.statistic)
        count,v,num,low,high=stats(n,series)
        reason=''
        if count<s.min_n:
            reason='min_history'
        elif not np.isfinite(v):
            reason='zero_variance'
            if s.statistic=='half_life' and np.isfinite(results[2][0]):
                reason='oscillatory' if results[2][0]<=0 else 'nondecaying'
        ci_reason='insufficient_bootstrap' if num<250 else ''
        if reason:
            low=high=np.nan
            ci_reason='point_undefined'
        yield dict(block=block,ticker=ticker,h=0,field=s.field,estimate=v,n=count,reason=reason,
                   ci_low=low,ci_high=high,ci_reason=ci_reason,bootstrap_defined=num,unit=s.unit,support=s.support)


def capture(get=values,read=bars):
    rng=np.random.Generator(np.random.PCG64(600000))
    profiles,counts,axes,hashes=[],[],[],[]
    details={'VALUES_RV':[],'VALUES_BARS':[],'MARKET_VALUES':[]}
    for block in BOUNDS:
        p=get(block)
        dates,y=market(p)
        common=indices(len(dates),rng)
        for i,ticker in enumerate(TICKERS):
            x=p.loc[p.ticker==ticker]
            hashes.append(audit(x,block,ticker,'S01'))
            b=read(block,ticker)
            b.insert(0,'ticker',ticker)
            hashes.append(audit(b,block,ticker,'S02'))
            rv,bar=daily(x),intraday(b)
            m=pd.DataFrame(dict(date=dates,logrv=y[:,i],market=other(y,i)))
            for which,name,v,ix in [('MARKET','MARKET_VALUES',m,common),('RV','VALUES_RV',rv,indices(len(rv),rng)),
                                     ('BARS','VALUES_BARS',bar,indices(len(bar),rng))]:
                details[name].append(v.assign(ticker=ticker,block=block))
                profiles.extend(profile(which,ticker,block,v,ix))
            for h in [1,5,22]:
                n,pairs,pos=support(x,h)
                target=x.rv.iloc[h:]
                axes.append(dict(block=block,ticker=ticker,h=h,n_axis=n,n_origins_with_target=pairs,n_mature=pairs,
                          n_target_positive=pos,n_target_zero=target.eq(0).sum(),n_target_nonfinite=(~np.isfinite(target)).sum()))
            counts.append(dict(rv_dates=x.date.nunique(),rv_positive=(x.rv>0).sum(),rv_negative=(x.rv<0).sum(),
                    selected_bar_rows=bar.bars.sum(),turnover_valid_days=bar.turnover_valid.sum(),
                    energy_valid_days=bar.energy_valid.sum(),
                    **{a+'_n':bar[a].count() for a in FIELDS.loc[FIELDS.support=='BARS','primitive']},block=block,ticker=ticker,n_axis=len(x),n_zero=x.rv.eq(0).sum(),
                    n_nonfinite=(~np.isfinite(x.rv)).sum(),n_missing=p.date.nunique()-len(x),
                    n_bar_dates=len(bar),n_valid=bar.usable.sum(),n_open=bar.open_complete.sum(),
                    n_close=bar.close_complete.sum()))
    assert len(profiles)==1768 and len(axes)==204
    return dict(PROFILE=pd.DataFrame(profiles),TASK_SUPPORT=pd.DataFrame(axes),
                INPUT_AUDIT=pd.DataFrame(hashes),COVERAGE=pd.DataFrame(counts),
                **{k:pd.concat(a,ignore_index=True) for k,a in details.items()})
