import copy
import numpy as np
import pandas as pd
import pytest
from check import count_goals,bootstrap,TARGET,metrics,TICKERS

def perfect():
    return {p:{s:dict(zip(('sharpe','ret','dd','wr'),(v[0],v[1],-v[2],v[3]))) for s,v in TARGET.items()} for p in ('MAIN','2022_2025')}

def test_sixteen_stops_but_fifteen_never_does():
    x=perfect();assert count_goals(x)['passed']==16 and count_goals(x)['stop']
    x['2022_2025']['S3']['ret']=15.785882352941178
    assert count_goals(x)['passed']==15 and not count_goals(x)['stop']

def test_display_rounding_is_not_a_pass():
    x=perfect();x['2022_2025']['S3']['ret']=16.4-1e-8
    assert format(x['2022_2025']['S3']['ret'],'.2f')=='16.40'
    assert count_goals(x)['passed']==15

@pytest.mark.parametrize('bad',[float('nan'),float('inf')])
def test_nonfinite_never_passes(bad):
    x=perfect();x['MAIN']['S3']['wr']=bad
    with pytest.raises(ValueError):count_goals(x)

def test_positive_constant_bootstrap_and_reset():
    x=[np.ones(48),np.ones(36)*2];a=[np.ones(48,bool),np.ones(36,bool)]
    assert bootstrap(x,a)==bootstrap(x,a)
    assert bootstrap(x,a)['lower_quantile']==1 and bootstrap(x,a)['positive']

def test_empty_half_is_failure_not_zero_fake_success():
    r=bootstrap([np.ones(48),np.ones(36)],[np.zeros(48,bool),np.ones(36,bool)])
    assert not r['positive'] and r['lower_quantile'] is None and r['empty_half_repeats'][0]==10000

def test_full_calendar_circular_three_known_answer():
    x=[np.arange(48,dtype=float),np.arange(36,dtype=float)];a=[np.arange(48)%4==0,np.arange(36)%3==0]
    rng=np.random.Generator(np.random.PCG64(131));values=[]
    for effect,touched in zip(x,a):
        n=len(effect);starts=rng.integers(0,n,(10000,n//3));ans=[]
        for row in starts:
            ix=[(int(start)+j)%n for start in row for j in range(3)];selected=[effect[i] for i in ix if touched[i]];ans.append(sum(selected)/len(selected) if selected else -float('inf'))
        values.append(ans)
    expected=sorted(min(a,b) for a,b in zip(*values))[166]
    assert bootstrap(x,a)['lower_quantile']==pytest.approx(expected,abs=1e-14)

def test_independent_metric_known_answer_and_next_execution():
    dates=pd.date_range('2015-01-05',periods=40);parts=[]
    for ticker in TICKERS:parts.append(pd.DataFrame(dict(date=dates,ticker=ticker,pos=.5,g_close=.01,g_next=.005,cost=.001,entries=0.,scale=17/3)))
    q=pd.concat(parts,ignore_index=True);rate=pd.Series(0.,index=dates)
    full=metrics(q,rate,4);later=metrics(q,rate,4,'g_next')
    assert full['ret']==9 and full['wr']==100 and full['dd']==0 and full['sharpe']==0
    assert later['ret']==4 and len(full['per_ticker'])==17

def test_synthetic_round_coverage_without_reading_any_candidate(monkeypatch):
    import check as C
    dates=pd.DatetimeIndex([pd.Timestamp(y,m,5)+pd.Timedelta(days=i) for y in range(2015,2022) for m in range(1,13) for i in range(4)])
    parts=[pd.DataFrame(dict(date=dates,ticker=t,pos=.1,g_close=.0005,g_next=.00045,cost=.0001,entries=0.,scale=17/3)) for t in TICKERS]
    baseline=pd.concat(parts,ignore_index=True).sort_values(['date','ticker']);candidate=baseline.copy();change=candidate.ticker.isin(TICKERS[:3]);candidate.loc[change,'pos']+=.01;candidate.loc[change,'g_close']+=.0001;candidate.loc[change,'cost']+=.00001
    monkeypatch.setattr(C,'load',lambda path,*args:baseline.copy() if str(path).endswith('daily.parquet') else candidate.copy())
    monkeypatch.setattr(C,'rates',lambda train:pd.Series(0.,index=pd.date_range('2015-01-01','2021-12-30')))
    monkeypatch.setattr(C,'sha',lambda path:'c23902d96518dfbe15d7998a1d25dd104892061e24baa3906e2377a738138c2d' if str(path).endswith('daily.parquet') else 'inert-artificial-input-not-an-actual-file')
    r=C.round_check(51)
    assert set(r['candidates'])=={'51A','51B','51C'}
    for row in r['candidates'].values():
        assert row['metrics']['h1']['affected_months']==48 and row['metrics']['h2']['affected_months']==36
        assert row['metrics']['h1']['affected_tickers']==row['metrics']['h2']['affected_tickers']==3
        assert row['metrics']['h1']['coverage_sufficient'] and row['bootstrap']['positive']
