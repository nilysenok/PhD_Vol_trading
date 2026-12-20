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


CAP=447  # 448 physical lines including the repeated header.


def segment(n,index):
    first=location(n)
    assert type(index) is int and index>=1
    return first if index==1 else first.with_name(first.stem+'_'+str(index)+'.csv')


def read(n):
    first=location(n)
    names=set(ROOT.glob(first.stem+'_*.csv'))
    if first.exists():
        names.add(first)
    assert names=={segment(n,i+1) for i in range(len(names))}
    data=[]
    for i in range(1,len(names)+1):
        log=segment(n,i)
        assert log.resolve()==log and log.is_file()
        with log.open(encoding='utf-8',newline='') as f:
            src=csv.reader(f,strict=True)
            assert next(src,None)==HEADER
            rows=list(src)
            assert 0<len(rows)<=CAP and (len(rows)==CAP or i==len(names))
            assert src.line_num==len(rows)+1
        assert all(len(row)==5 and row[0]==n for row in rows)
        data.extend(rows)
    track(data)
    return data


def track(rows):
    assert len(set(map(tuple,rows)))==len(rows)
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
    rows=read(n)
    index,offset=divmod(len(rows),CAP)
    log=segment(n,index+1)
    item=[n,kind,task,event,datetime.now(MSK).isoformat(timespec='milliseconds')]
    track([*rows,item])
    assert log.resolve()==log
    with log.open('a' if offset else 'x',encoding='utf-8',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        if not offset:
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
