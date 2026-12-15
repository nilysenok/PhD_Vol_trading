"""Synthetic K564 features and temporal/SHA controls; no real readers."""
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import noise561 as n, bv558


def make(date='2016-02-02',returns=(.1,.2,-.3,.4)):
    day=pd.Timestamp(date)
    stamps=[day-pd.Timedelta(hours=6)]+[day+pd.Timedelta(hours=10,minutes=10*i) for i in range(len(returns))]
    prices=np.r_[1.,np.exp(np.cumsum(returns))]
    bars=pd.DataFrame(dict(timestamp=stamps,open=prices,close=prices))
    raw=bv558.rebuild(bars).reset_index()
    return bars,raw


def test_shared_quote_and_retention_formula():
    bars,raw=make();daily,peak,_=n.local('OWN',bars,raw)
    row=daily.iloc[0];r=np.log(bars.close.to_numpy()[1:]/bars.close.to_numpy()[:-1]);x,y,z=r[1:]
    norm=(x*x+y*y+z*z)/3
    d=((abs(x*y)+abs(y*z))/2-abs(x*z))/norm;a=-(x*y+y*z)/(2*norm)
    f=raw.jump.iloc[0]/raw.rv.iloc[0]
    np.testing.assert_allclose(row[n.EXTRA[5]+[n.X[5]]],[1,d,a,max(d,0),max(a,0),max(d,0)*max(a,0),max(d,0)*f,max(a,0)*f,max(d,0)*max(a,0)*f])
    assert row[n.OK[5]]==1 and d>0 and a>0
    gap=r[0];after=r[1:].sum();h=2*gap*after/(gap*gap+after*after)
    np.testing.assert_allclose(row[n.EXTRA[22]+[n.X[22]]],[np.sign(gap),np.sign(after),after*after/raw.rv.iloc[0],h,gap*gap/(gap*gap+after*after),h*gap*gap/raw.rv.iloc[0]])
    assert row[n.OK[22]]==1 and h>0
    assert row.regular_fraction==.75 and len(peak)==1


def test_gap_sign_zero_energy_and_missing_fourth_close():
    for after,expected in [(-.1,-1),(0.,0),(.1,1)]:
        b,r=make(returns=(.3,after,0.,0.));d,_,_=n.local('A',b,r)
        assert np.sign(d.retention.iloc[0])==expected and d[n.OK[22]].iloc[0]==1
    b,r=make(returns=(0.,0.,0.,0.));d,peak,_=n.local('A',b,r)
    assert d[n.OK.values()].eq(0.).all().all() and peak.empty
    for k in n.X:assert d[n.EXTRA[k]+[n.X[k]]].eq(0.).all().all()
    assert d.first_share.iloc[0]==d.quadratic_concentration.iloc[0]==0.
    b,r=make(returns=(.2,.1,.1));d,_,_=n.local('A',b,r)
    assert d[n.OK[22]].iloc[0]==0 and d[n.OK[5]].iloc[0]==0


def test_twenty_minute_hole_not_compressed():
    b,r=make();b.loc[2:,'timestamp']+=pd.Timedelta(minutes=10)
    raw=bv558.rebuild(b).reset_index();d,_,_=n.local('A',b,raw)
    assert d[n.OK[5]].iloc[0]==d[n.OK[22]].iloc[0]==0
    assert d.regular_fraction.iloc[0]==.5


def test_initial_day_has_no_first_transition():
    b,r=make();b=b.iloc[1:].reset_index(drop=True);r=bv558.rebuild(b).reset_index()
    d,_,_=n.local('A',b,r)
    assert d.first_share.iloc[0]==0 and d[n.OK[22]].iloc[0]==0
    assert d.regular_fraction.iloc[0]==1.
    b=pd.DataFrame(dict(timestamp=pd.to_datetime(['2016-01-11 12:00']),close=[1.]))
    raw=pd.DataFrame(dict(date=pd.to_datetime(['2016-01-11']),rv=[0.],jump=[0.]))
    d,_,_=n.local('A',b,raw);assert d.eq(0.).all().all()


def test_peer_interval_time_matching_zero_donor_self_and_irAO():
    day=n.BREAK
    b,r=make(str(day.date()),returns=(np.log(2),np.log(2),-np.log(2),0.))
    info,peak,own=n.local('OWN',b,r)
    assert peak.begin.iloc[0]==day+pd.Timedelta(hours=10)
    peak['index']=0
    donors=[own]
    for ticker,sign in [('B',1.),('ZERO',0.),('IRAO',-1.)]:
        q=own.copy();q['ticker']=ticker;q['r']=sign;donors.append(q)
    donors=pd.concat(donors,ignore_index=True)
    result=n.synchronous(peak,donors).iloc[0]
    assert result.donors==2/16 and result.peer_sign==.5 and result[n.OK[63]]==1
    assert result.peak_position==pytest.approx(1/3)
    assert result[n.X[63]]==pytest.approx(peak.energy.iloc[0]*.5)
    changed=donors.copy();changed.loc[changed.ticker.eq('OWN'),'r']=-99.
    pp=peak.copy();pp['r']=-99.
    assert n.synchronous(pp,changed).peer_sign.iloc[0]==.5
    sparse=donors[donors.ticker.isin(['OWN','B'])]
    assert n.synchronous(peak,sparse).eq(0.).all().all()
    wrong=donors.copy();wrong.loc[wrong.ticker.eq('B'),'end']+=pd.Timedelta(minutes=10)
    assert n.synchronous(peak,wrong).eq(0.).all().all()


def bundle(mapping):
    raw=[];daily=[];peaks=[];donors=[]
    for ticker,b in mapping.items():
        r=bv558.rebuild(b).reset_index();r.insert(0,'ticker',ticker);raw.append(r)
    frame=pd.concat(raw,ignore_index=True)
    for ticker,g in frame.groupby('ticker',sort=False):
        d,p,q=n.local(ticker,mapping[ticker],g);daily.append(d);peaks.append(p);donors.append(q)
    daily=pd.concat(daily).reindex(frame.index)[n.LOCAL]
    peak=pd.concat(peaks,ignore_index=True)
    if len(peak):daily.loc[peak['index'],n.EXTRA[63]+[n.X[63],n.OK[63]]]=n.synchronous(peak,pd.concat(donors,ignore_index=True)).to_numpy()
    valid=frame.rv.mask(frame.ticker.eq('IRAO')&frame.date.eq(n.BREAK))
    frame['B']=valid.groupby(frame.ticker).transform(lambda a:a.shift().rolling(22).mean())
    return frame,daily


def long_bars():
    dates=pd.bdate_range('2014-11-03','2015-03-16');out={}
    for j,ticker in enumerate(['IRAO','B','C']):
        times=[];prices=[];value=1.
        for i,day in enumerate(dates):
            for k,change in enumerate([.01,.02,-.03,.04,.01]):
                times.append(day+pd.Timedelta(hours=10,minutes=10*k));value*=np.exp(change*(j+1)*(1+.1*np.sin(i)))
                prices.append(value)
        out[ticker]=pd.DataFrame(dict(timestamp=times,open=prices,close=prices))
    return out


def test_physical_prefix_and_current_future_mutation():
    bars=long_bars();frame,daily=bundle(bars)
    original=frame[n.KEY].join(n.features(frame,daily)).set_index(n.KEY)
    cut=pd.Timestamp('2015-02-24');changed={}
    for t,b in bars.items():
        b=b.copy();b.loc[b.timestamp.ge(cut),'close']*=3.;changed[t]=b[b.timestamp.lt(cut+pd.Timedelta(days=1))].reset_index(drop=True)
    f,d=bundle(changed);result=f[n.KEY].join(n.features(f,d)).set_index(n.KEY)
    pd.testing.assert_frame_equal(original.loc[result.index],result,check_exact=True)
    own=frame.ticker.eq('IRAO')&frame.date.eq(n.BREAK)
    assert n.features(frame,daily).loc[own,'log_scale'].notna().all()
    assert n.features(frame,daily).loc[frame.ticker.eq('IRAO')&frame.date.eq(n.BREAK+pd.Timedelta(days=1)),'log_scale'].isna().all()


def test_prepare_bound_sha_and_targets_with_mocks(monkeypatch):
    n.prepare.cache_clear()
    def forbidden(*args,**kwargs):raise AssertionError('no source I/O')
    monkeypatch.setattr(n.audit,'matrix',forbidden)
    with pytest.raises(ValueError):n.prepare('2026-03-02')
    bars=long_bars();raw,_=bundle(bars);raw=raw[['ticker','date','rv','jump','bv']]
    x=raw.copy();x['B']=x.rv.mask(x.ticker.eq('IRAO')&x.date.eq(n.BREAK)).groupby(x.ticker).transform(lambda a:a.shift().rolling(22).mean())
    z=x[n.KEY].copy();z['tp']=x.groupby('ticker').date.shift(-1);z['y']=x.groupby('ticker').rv.shift(-1);z=z.dropna()
    end='2016-12-31';refs=pd.DataFrame([dict(end=end,ticker=t,source_sha=n.audit.digest(g),sha256=n.audit.digest(bars[t])) for t,g in raw.groupby('ticker')])
    monkeypatch.setattr(n.audit,'matrix',lambda e:raw.copy());monkeypatch.setattr(n.audit,'read',lambda t,e:bars[t].copy())
    monkeypatch.setattr(n.pd,'read_csv',lambda path:refs.copy());monkeypatch.setattr(n.mem,'prepare',lambda e:(x.copy(),z.copy(),None))
    first,pairs,_=n.prepare(end);assert pairs.observed.eq(pairs.y).all() and len(first)==len(x)
    for k in n.X:
        bad=first[n.OK[k]].eq(0.);assert first.loc[bad,n.EXTRA[k]+[n.X[k]]].eq(0.).all().all()
    n.prepare.cache_clear();refs.loc[0,'source_sha']='changed'
    with pytest.raises(ValueError,match='A558 changed'):n.prepare(end)
    n.prepare.cache_clear()
