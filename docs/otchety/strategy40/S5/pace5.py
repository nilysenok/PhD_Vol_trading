"""Append one timing event or summarise the union of intervals. Outside signed study inputs."""
import csv
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
import math
import os
import re
import sys

MSK=timezone(timedelta(hours=3))
ROOT=Path(__file__).resolve().parent
CATEGORIES=('ROUND','CALC','VERIFY','DOC','WAIT','CODE')
HEADER=['round','kind','task','event','moscow']


def location(n):
    assert re.fullmatch(r'0[1-9]|[1-3][0-9]|40',n)
    return ROOT/('PACE'+n+'.csv')


def read(n):
    log=location(n)
    if not log.exists():
        return []
    with log.open(encoding='utf-8',newline='') as f:
        header,*rows=csv.reader(f,strict=True)
    assert header==HEADER
    return rows


def track(rows):
    opened={}
    closed=defaultdict(list)
    last=None
    for n,k,task,event,t in rows:
        key=(n,k,task)
        when=datetime.fromisoformat(t)
        assert when.tzinfo==MSK and (last is None or when>=last)
        assert re.fullmatch(r'0[1-9]|[1-3][0-9]|40',n) and k in CATEGORIES
        assert re.fullmatch('[a-z][a-z0-9_]{0,40}',task)
        if event=='START':
            assert key not in opened
            opened[key]=when
        else:
            assert event=='END' and key in opened
            closed[n,k].append((opened.pop(key),when))
        last=when
    return opened,closed


def union(spans):
    end=None
    durations=[]
    for a,b in sorted(spans):
        assert a<=b
        if end is None or end<a:
            end=a
        if b>end:
            durations.append((b-end).total_seconds())
            end=b
    return math.fsum(durations)


def add(n,kind,task,event):
    log=location(n)
    rows=read(n)
    item=[n,kind,task,event,datetime.now(MSK).isoformat(timespec='milliseconds')]
    track([*rows,item])
    assert log.resolve()==log
    with log.open('a' if rows else 'x',encoding='utf-8',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        if not rows:
            writer.writerow(HEADER)
        writer.writerow(item)
        f.flush()
        os.fsync(f.fileno())
    assert read(n)==[*rows,item]
    print(*item)


def report(n):
    opened,closed=track(read(n))
    for k in CATEGORIES:
        print(k,round(union(closed[n,k]),3))
    work=[span for k in CATEGORIES if k not in ('ROUND','WAIT') for span in closed[n,k]]
    busy=union(work)
    only=union(work+closed[n,'WAIT'])-busy
    print('work',round(busy,3),'wait_without_recorded_work',round(only,3))
    for (q,k,task),stamp in opened.items():
        if n==q:
            print('active',k,task,stamp.isoformat())


if __name__=='__main__':
    if not __debug__:
        raise ValueError('checks required')
    if len(sys.argv)==2:
        report(sys.argv[1])
    else:
        add(*sys.argv[1:])
