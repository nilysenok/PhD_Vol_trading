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
