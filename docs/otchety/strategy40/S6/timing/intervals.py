"""Measure unions of recorded wall-clock intervals, keeping overlaps and missing data explicit."""
import csv
from collections import Counter
from datetime import datetime
from pathlib import Path
import subprocess


def when(v):
    return int(datetime.strptime(v,"%Y-%m-%dT%H:%M:%S%z").timestamp())


def commit(rev):
    return int(subprocess.check_output(["git","show","-s","--format=%ct",rev],cwd=Path(__file__).parent))


def intervals(rows,close):
    opened={}
    for row in rows:
        at=when(row["msk"])
        if at>=close:
            break
        k=(row["id"],row["category"])
        if row["action"]=="start":
            if k in opened:
                raise ValueError(k)
            opened[k]=at
        if row["action"]=="end":
            yield opened.pop(k),at,*k
    for k,start in opened.items():
        yield start,close,*k


def count(spans,lo,hi):
    times=sorted({x for a,b,*_ in spans for x in (a,b) if lo<x<hi}|{lo,hi})
    states=Counter()
    for a,b in zip(times,times[1:]):
        categories={k for l,r,_,k in spans if l<=a and b<=r}
        states[tuple(sorted(categories))]+=b-a
    if sum(states.values())!=hi-lo:
        raise ValueError("unclosed")
    return dict(total=hi-lo,missing=states[()],overlap=sum(v for k,v in states.items() if len(k)>1),
                only_wait=states[("wait",)],
                **{name:sum(v for k,v in states.items() if name in k) for name in
                   ("calc","independent","docs","wait")})


if __name__=="__main__":
    with Path(__file__).with_name("events06.csv").open() as stream:
        events=list(csv.DictReader(stream))
    end=commit("2f59fc3c5")
    spans=list(intervals(events,end))
    own=[row for row in spans if not row[2].startswith("S506") and
         row[2] not in ("S6_scope","S6_prior_source_audit")]
    for begin in (commit("9141b1321"),commit("3acb0780d"),when("2026-12-20T13:40:30+03:00")):
        print(datetime.fromtimestamp(begin),datetime.fromtimestamp(end),count(own,begin,end))
    print("all",count(spans,commit("9141b1321"),end))
