"""Generated C109 fixtures only; no external market or saved historical sources."""
import pandas as pd
import numpy as np
from c109_independent_training import GROUPS

TICKERS=sorted(t for group in GROUPS for t in group)


def selected_samples(name='S5-1',count=1000,signal='2014-06-01',label='2014-12-30'):
    rows=[]
    for i in range(count):
        row=dict(sample_id=f'{name}|unit{i}',centre_id=name,ticker=TICKERS[i%17],
            signal_time=pd.Timestamp(signal)+pd.Timedelta(minutes=i),
            label_end=pd.Timestamp(label),status='closed',defined=True,y_exc=.0025,U=1)
        row.update({'x'+str(j):0. for j in range(8)})
        rows.append(row)
    return pd.DataFrame(rows)


def execution_case(name,day='2015-01-05'):
    from c109_independent_training import train_schedule
    day=pd.Timestamp(day);times=pd.date_range(day+pd.Timedelta(hours=11,minutes=50),periods=4,freq='10min')
    frames={t:pd.DataFrame(dict(vremya=times,den=times.normalize(),open=[100.,97.,96.,100.],
        high=110.,low=90.,close=[100.,98.,100.,100.],volume=1.,div=0.)) for t in TICKERS}
    samples=selected_samples(name,1700 if name.endswith('-3') else 1000)
    schedule=train_schedule(samples,name,[day.year],observed_times=[day.normalize()])
    opportunities=[]
    for ticker in TICKERS:
        row=dict(ticker=ticker,day=day,signal_bar=0,signal_time=times[0]+pd.Timedelta(minutes=10),
            ready=True,eligible=True,lower=99.,target=110.,deadline_days=2 if name.endswith('-3') else 3)
        row.update({'x'+str(i):0. for i in range(8)});opportunities.append(row)
    return frames,pd.DataFrame(opportunities),schedule


def positive_market(recovery=False,cold=False,year=2015):
    count=75 if cold else 150
    days=list(pd.bdate_range('2014-01-02',periods=count))
    days+=list(pd.bdate_range(f'{year}-01-05',periods=4))
    if not cold and year==2015:
        days+=list(pd.bdate_range('2017-01-05',periods=4))
    if cold:
        days+=list(pd.bdate_range(f'{year}-02-02',periods=60))
        days+=list(pd.bdate_range(f'{year}-07-02',periods=4))
    days=sorted(set(days))
    times=pd.DatetimeIndex([d+pd.Timedelta(hours=10,minutes=10*i) for d in days for i in range(49)])
    slot=np.tile(np.arange(49),len(days));op=np.full(len(times),100.5);cl=op.copy()
    vintage=np.repeat(np.arange(len(days)),49);volume=np.ones(len(times))
    volume[(slot<=11)&(vintage%2==1)]=4.
    if recovery:
        cl[slot==11]=99.;op[slot==12]=98.;cl[slot==12]=101.;op[slot==13]=101.
    else:
        cl[slot==11]=101.;op[slot==12]=99.;cl[slot==17]=101.;op[slot==18]=103.
    op[(slot==12)&(vintage%2==1)]=99. if recovery else 98.
    frames={t:pd.DataFrame(dict(vremya=times,den=times.normalize(),open=op.copy(),close=cl.copy(),
        high=104.,low=98.,volume=volume.copy(),div=0.)) for t in TICKERS}
    return dict(bary=frames,bumagi=TICKERS,stavka=pd.Series(0.,index=pd.date_range(days[0],days[-1])))


def small_market():
    day=pd.Timestamp('2015-01-05');times=pd.date_range(day+pd.Timedelta(hours=10),periods=14,freq='10min')
    frames={t:pd.DataFrame(dict(vremya=times,open=100.,close=100.,high=101.,low=99.,volume=1.,div=0.)) for t in TICKERS}
    return dict(bary=frames,bumagi=TICKERS,stavka=pd.Series(0.,index=[day]))


def callbacks(pipeline,positive=False):
    from c109_independent_stage import NAMES,VIEWS
    from c109_independent_book import assemble
    from c107_book import prepare_market_boundary
    from c109_inputs import input_proof
    recovery=positive_market(True) if positive else small_market()
    accept=positive_market(False) if positive else recovery
    caches={'recovery':{},'accept':{}}
    functions={n:lambda name=n:pipeline(recovery if not name.endswith('-3') else accept,name,
        years=list(range(2015,2022)),cache=caches['accept' if name.endswith('-3') else 'recovery']) for n in NAMES}
    def control():
        market=prepare_market_boundary(recovery)
        tables=assemble(market,{t:np.zeros(len(raw)) for t,raw in market['bary'].items()})
        calendar=pd.DatetimeIndex(market['dni'])
        tables['source_calendar']=pd.DataFrame(dict(date=calendar,cal=[1]+[
            (calendar[i]-calendar[i-1]).days for i in range(1,len(calendar))],
            annual_rate=market['stavka'].reindex(calendar).to_numpy(float)))
        view=dict(tables=tables,market=market,metadata=dict(
            synthetic_reference='injected cash; public legacy E not exercised',input_arrays=input_proof(market)))
        return dict(views={key:view for key in VIEWS})
    functions.update(control_S5=control,control_S6=control)
    return functions


def lifecycle_provenance():
    from pathlib import Path
    from c104_provenance import target_snapshot
    root=Path(__file__).resolve().parents[4]
    return dict(synthetic=True,target_csv=target_snapshot(root/'docs/plany/diap/celi_chestnyj.csv'))
