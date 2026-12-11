"""Indexed saved passive-ledger/U/calendar proof, no ETL/signal/model generation."""
import numpy as np
import pandas as pd
from c109_independent_teacher import prepare,campaign
from c109_independent_saved_models import index_groups
from c109_independent_tables import parse_decimal


def sources(tables,source_end=None):
    raw=tables['positions'];calendar=tables['source_calendar']
    frames={t:p.sort_values('bar').reset_index(drop=True) for t,p in raw.groupby('ticker',sort=True)}
    if len(frames)!=17 or raw.duplicated(['ticker','bar']).any():
        raise ValueError('saved fixed17/input bar identity corrupt')
    for frame in frames.values():
        times=pd.DatetimeIndex(frame.vremya)
        if frame.bar.tolist()!=list(range(len(frame))) or times.has_duplicates or not times.is_monotonic_increasing:
            raise ValueError('saved own bar coverage/order corrupt')
        if len(times)>1 and (np.diff(times.values)<np.timedelta64(10,'m')).any():
            raise ValueError('overlapping own M10 clocks')
        if (times<pd.Timestamp('2014-01-01')).any() or (source_end and (times>=pd.Timestamp(source_end)+pd.Timedelta(days=1)).any()):
            raise ValueError('saved raw outside allowed development frame')
        if not frame.position.isin([0,1]).all() or frame.loc[times<pd.Timestamp('2015-01-01'),'position'].any():
            raise ValueError('new actual binary/fresh2015 invariant')
    dates=pd.DatetimeIndex(sorted(pd.to_datetime(raw.vremya).dt.normalize().unique()))
    if not dates.equals(pd.DatetimeIndex(calendar.date)):
        raise ValueError('GLOBALK differs from observed17 union')
    gaps=[1]+[(dates[i]-dates[i-1]).days for i in range(1,len(dates))]
    if list(calendar.cal)!=gaps:
        raise ValueError('GLOBALK gap reset/corrupt')
    rates=pd.Series(calendar.annual_rate.to_numpy(float),index=dates)
    financial=tables['rate'].set_index('date')['rate'].reindex(dates)
    if not np.isfinite(rates).all() or not np.array_equal(financial.to_numpy(),rates.to_numpy()):
        raise ValueError('saved rates/financial view mismatch')
    return frames,dates,rates,{t:prepare(f,dates,rates) for t,f in frames.items()}


def passive_exit(source,entry,lower,target,holding):
    times=source['times'];date=times[entry].normalize()
    deadline=min(date+pd.offsets.BDay(holding)+pd.Timedelta(hours=18),
                 date+pd.offsets.BDay(6)+pd.Timedelta(hours=10))
    pending=False
    for i in range(entry,len(times)):
        if times[i]>=deadline or pending:
            return i,deadline
        if float(source['volume'][i])>0 and (source['close'][i]<=lower or source['close'][i]>=target):
            pending=True
    return None,deadline


def verify_papers(tables,frames,calendar,prepared):
    papers=tables['paper_campaigns'];opps=tables['opportunities']
    if papers.sample_id.duplicated().any() or opps.sample_id.duplicated().any() or set(papers.sample_id)!=set(opps.sample_id):
        raise ValueError('clock/paper ID inventory missing/duplicate')
    expected={(t,d) for t in frames for d in calendar if d.weekday()<5}
    observed={(r.ticker,pd.Timestamp(r.signal_time).normalize()) for r in opps.itertuples()}
    if observed!=expected or len(observed)!=len(opps):
        raise ValueError('full fixed-noon opportunity inventory omitted')
    days=index_groups(tables['paper_days'],['sample_id']);ledger=index_groups(tables['paper_ledger'],['sample_id'])
    if (set(days)|set(ledger))-set(papers.sample_id):
        raise ValueError('paper component references unknown campaign')
    opportunities=opps.set_index('sample_id').to_dict('index')
    for row in papers.to_dict('records'):
        _paper(row,opportunities[row['sample_id']],prepared[row['ticker']],
               days.get(row['sample_id']),ledger.get(row['sample_id']))


def _paper(row,opp,source,days,ledger):
    time=pd.Timestamp(row['signal_time']);times=source['times'];date=time.normalize()
    signal=int(times.searchsorted(time-pd.Timedelta(minutes=10)))
    exact=signal<len(times) and times[signal]==time-pd.Timedelta(minutes=10)
    if time.hour!=12 or time.minute or date.weekday()>4:
        raise ValueError('paper clock moved')
    if bool(row['defined'])!=bool(opp['ready']):
        raise ValueError('paper feature availability differs from opportunity')
    if bool(opp['ready']) and (not exact or source['volume'][signal]<=0):
        raise ValueError('opportunity uses missing/zero-volume noon signal')
    status=row['status']
    if status not in ('closed','unfinished','unexecuted'):
        raise ValueError('unknown paper status')
    if bool(row['paper_eligible'])!=bool(opp['eligible']):
        raise ValueError('paper price guard changed')
    available=bool(opp['ready']) and bool(opp['eligible']) and exact and signal+1<len(times)
    if available:
        fill=signal+1
        available=times[fill].normalize()==date and times[fill]<date+pd.Timedelta(hours=18)
        if available and 'zapret_div' in source:
            available=not bool(source['zapret_div'][fill])
    if (status!='unexecuted')!=available:
        raise ValueError('paper executable action silently omitted/invented')
    fills=[] if ledger is None else ledger.sort_values('bar').to_dict('records')
    if len(fills)!={'closed':2,'unfinished':1,'unexecuted':0}[status]:
        raise ValueError('paper fill/fee inventory corrupt')
    for i,fill in enumerate(fills):
        expected=row['entry_bar'] if i==0 else row['exit_bar']
        if fill['bar']!=expected or fill['x']!=(1 if i==0 else 0) or fill['fee']!=.0005:
            raise ValueError('paper isolated unit fees/actions corrupt')
    if status=='unexecuted':
        if any(pd.notna(row[k]) for k in ('label_end','ticks','U','U_ticks','y_exc','nominal','rf_cost',
                                         'exit_bar','window_start','window_end')) or days is not None:
            raise ValueError('unexecuted paper assigned observed label')
        return
    entry=int(row['entry_bar'])
    if not exact or entry!=signal+1 or times[entry].normalize()!=date or times[entry]>=date+pd.Timedelta(hours=18):
        raise ValueError('paper next-open/date fill corrupt')
    if 'zapret_div' in source and bool(source['zapret_div'][entry]):
        raise ValueError('paper dividend-ban entry')
    exit,deadline=passive_exit(source,entry,float(row['lower']),float(row['target']),int(row['deadline_days']))
    if status=='unfinished':
        if exit is not None or any(pd.notna(row[k]) for k in ('label_end','ticks','U','U_ticks','y_exc','nominal','rf_cost',
                                                             'exit_bar','window_start','window_end')) or days is not None:
            raise ValueError('right-mark/unfinished paper has closed evidence')
        return
    if exit!=int(row['exit_bar']):
        raise ValueError('passive paper observed exit corrupt')
    result=campaign(source,entry,exit)
    if (pd.Timestamp(row['label_end'])!=result['label_end'] or parse_decimal(row['ticks'])!=result['ticks']
            or int(row['U'])!=result['U'] or parse_decimal(row['U_ticks'])!=result['U_ticks']):
        raise ValueError('paper label availability/target ticks/U corrupt')
    if not np.isclose(float(row['y_exc']),result['y_exc'],atol=1e-12,rtol=0):
        raise ValueError('UNITEXCESS teacher corrupt')
    _days(days,result['days'])


def _days(observed,expected):
    if observed is None or observed.den.duplicated().any():
        raise ValueError('paper day evidence omitted/duplicate')
    truth={r['den']:r for r in expected}
    seen=set()
    for row in observed.to_dict('records'):
        day=pd.Timestamp(row['den']);seen.add(day)
        if day not in truth:
            raise ValueError('paper day outside financial window')
        for field in ('net','eksp','calendar_gap','annual_rate','rf_unit','rf_cost','excess',
                      'price_gap','price_body','dividend','fee'):
            if not np.isclose(row[field],truth[day][field],rtol=0,atol=1e-12):
                raise ValueError('paper nominal/exposure/RF component corrupt')
        for field in ('active','win','u'):
            if row[field]!=truth[day][field]:
                raise ValueError('nominal active-zero/win/U mask corrupt')
    if any((r['net']!=0 or r['eksp']!=0) for d,r in truth.items() if d not in seen):
        raise ValueError('observed own financial day omitted')
