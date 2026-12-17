"""Own dated receipt, prefix, journal and teacher audit from supplied objects."""
from datetime import date,datetime,time,timedelta,timezone
from zoneinfo import ZoneInfo
from hashlib import sha256
import json

POLICY='DATED_DAILYBAR_REPLAY_V1'
M=ZoneInfo('Europe/Moscow')


def digest(value):return sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def clock(frame,names,tag,end,audit,teacher_counts):
    raw=sorted((r.ticker,str(r.date.date()),float(r.rv).hex(),float(r.jump).hex()) for r in frame.itertuples(index=False))
    snapshot=digest([(d,n,rv,jump) for n,d,rv,jump in raw])
    rows=sorted((d,n,digest((d,n,rv,jump,'S01_DEV_DATED_BAR_V1',snapshot))) for n,d,rv,jump in raw)
    row_manifest=digest((names,snapshot,POLICY,rows))
    session=digest((snapshot,'2014-01-01',end,{n:[d for d,name,_ in rows if name==n] for n in names}))
    assert len(audit['issue_ledger_sha256'])==64
    assert audit['policy']==POLICY and audit['historical_machine_ingestion_claim'] is False
    assert audit['row_manifest_sha256']==row_manifest and audit['session_clock_sha256']==session
    stop=date.fromisoformat(end);day=date(2015,1,1);last_warm=2015 if tag=='full' else 2017
    starts={date(y,3*q-2,1):(f'{y}Q{q}','teacher') for y in range(2015,last_warm+1) for q in (1,2,3,4)}
    starts[date(last_warm+1,1,1)]=(str(last_warm+1),'validation')
    expected=[];barriers=[];closed=[];active=None
    while day<=stop+timedelta(days=1):
        if day>date(2015,1,1) and day.day==1 and day.month in (1,4,7,10):
            prev=day-timedelta(days=1);q=f'{prev.year}Q{(prev.month-1)//3+1}'
            expected.append(dict(event='CLOSE00',day=str(day),quarter=q));barriers.append(('CLOSE00',day));closed.append(q)
        if day>stop:break
        if day in starts:
            active,phase=starts[day]
            expected.append(dict(event='FIT00',day=str(day),block=active,phase=phase));barriers.append(('FIT00',day))
        expected.append(dict(event='ISSUE09',day=str(day),block=active));barriers.append(('ISSUE09',day))
        day+=timedelta(days=1)
    journal=audit['event_order'];assert len(journal)==len(expected)
    params={}
    for actual,wanted in zip(journal,expected):
        assert {k:actual[k] for k in wanted}==wanted
        if wanted['event']=='FIT00':
            value=actual['parameter_sha256'];assert len(value)==64 and set(value)<=set('0123456789abcdef')
            params[wanted['block']]=value
        if wanted['event']=='ISSUE09':assert actual['parameter_sha256']==params[wanted['block']]
    assert len(audit['barriers'])==len(barriers)
    cache={}
    for record,(kind,day) in zip(audit['barriers'],barriers):
        stamp=datetime.combine(day,time(9 if kind=='ISSUE09' else 0),M).astimezone(timezone.utc).isoformat()
        if day not in cache:
            bodies=[h for d,n,h in rows if d<str(day)]
            cache[day]=(len(bodies),digest(bodies))
        count,prefix=cache[day]
        assert record==dict(kind=kind,cut_utc=stamp,policy=POLICY,historical_machine_ingestion_claim=False,prefix_sha256=prefix,rows=count)
    assert len(audit['teachers'])==len(closed)
    for row,q in zip(audit['teachers'],closed):
        year,quarter=int(q[:4]),int(q[-1]);month=quarter*3+1
        after=date(year+1,1,1) if month==13 else date(year,month,1)
        stamp=datetime.combine(after,time(0),M).astimezone(timezone.utc).isoformat()
        assert row==dict(quarter=q,cut_utc=stamp,kind='CLOSE00',native_teacher19=teacher_counts[q],
            origin_rule='POSITIVE_RECEIPT_NOT_POSITIVE_RV',session_clock_sha256=session)
    return dict(barriers=len(barriers),events=len(expected),quarters=len(closed),fit_blocks=sum(r['event']=='FIT00' for r in expected),
        clock_prefixes=len(cache),conditional_dated00_09=True)
