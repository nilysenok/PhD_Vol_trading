"""K693. Publication support only, no market panel."""
import csv
import io
import math
import sys
import subprocess
from collections import defaultdict
from datetime import datetime, date, time, timedelta, timezone
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from zoneinfo import ZoneInfo
from .round_batch import guard

ROOT=Path(__file__).resolve().parents[3]/'docs/plany/gibrid'
DIR=ROOT/'early_690'
DIGEST='aa5c48038a4e9ac9fd9a90719356ddf7a36dc5b08c1d7da932d00589ea48abcf'
NY=ZoneInfo('America/New_York')
MSK=ZoneInfo('Europe/Moscow')
UTC=timezone.utc
ONE=timedelta(days=1)


def read(payload,expected=DIGEST):
    if sha256(payload).hexdigest()!=expected:
        raise ValueError('source')
    data={}
    known=set()
    for r in csv.DictReader(io.StringIO(payload.decode())):
        day=date.fromisoformat(r['release'])
        snap=datetime.strptime(r['capture'],'%Y%m%d%H%M%S').replace(tzinfo=UTC)
        when=datetime.strptime(r['availability_utc'],'%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=UTC)
        if when!=datetime.combine(snap.date()+2*ONE,time(),UTC) or snap.date()<day:
            raise ValueError('lag')
        j=int(r['year'])-day.year
        x=int(r['rate8'])
        n=int(r['count'])
        key=day,j,x
        if key in known or n<=0 or j not in (0,1) or not 2014<=day.year<=2018:
            raise ValueError('key')
        known.add(key)
        info=data.setdefault(day,(when,snap,[],[]))
        if info[:2]!=(when,snap):
            raise ValueError('version')
        info[2+j].extend([x]*n)
    for d,(_,_,a,b) in data.items():
        a.sort()
        b.sort()
        if not a or not b:
            raise ValueError('term')
    if len(set(map(quarter,data)))!=len(data):
        raise ValueError('quarter')
    return data


def quarter(day):
    return day.year*4+(day.month-1)//3


def active(data,now):
    return max((d for d in data if data[d][0]<now),default=None)


def calendar(data,stop):
    mapping={quarter(d):d for d in data}
    events=defaultdict(list)
    first={}
    for i in range((stop-date(2014,1,1)).days):
        s=date(2014,1,1)+i*ONE
        now=datetime.combine(s,time(9),MSK)
        d=active(data,now)
        if not d:
            continue
        if d not in first:
            old=mapping.get(quarter(d)-1)
            first[d]=old if old and data[old][0]<now else None
        if now<datetime(d.year+1,12,31,tzinfo=NY):
            events['A',d,None].append(s)
        if now<datetime(d.year,12,31,tzinfo=NY):
            events['S',d,None].append(s)
            if first[d]:
                events['V',d,first[d]].append(s)
    return dict(events)


def stats(v):
    n=len(v)
    mu=F(sum(v),n)
    a,b,c=(v[(n*i-1)//4] for i in (1,2,3))
    return mu,F(sum(x*x for x in v),n)-mu**2,c-a,b,a+c-2*b


def bounds(a,b):
    n=math.lcm(len(a),len(b))
    def distance(x,y):
        return sum(F((x[i*len(x)//n]-y[i*len(y)//n])**2,n) for i in range(n))-(stats(x)[0]-stats(y)[0])**2
    low,high=distance(a,b),distance(a,b[::-1])
    if not 0<=low<=high:
        raise ValueError('bounds')
    return low,high


def entry(data,key,rounding):
    k,d,old=key
    def column(day,year):
        return [v+rounding*(v%2) for v in data[day][2+year-day.year]]
    a,b=column(d,d.year),column(d,d.year+1)
    ma,va,wa,_,_=stats(a)
    mb,vb,wb,cb,hb=stats(b)
    controls=[int(quarter(d)%4==j) for j in range(4)]
    controls+=[(data[d][0].date()-d).days,int(d<date(2014,9,1))]
    if k=='S':
        signal,upper=bounds(a,b)
        return signal,controls+[ma,mb,va,vb],upper
    if k=='V':
        mo,_,wo,_,_=stats(column(old,d.year))
        return wa-wo,controls+[wa,ma-mo],None
    return hb,controls+[wb,cb],None


def rank(rows):
    basis={}
    for row in rows:
        a=list(map(F,row))
        for i in sorted(basis):
            if a[i]:
                a=[x-a[i]*y for x,y in zip(a,basis[i])]
        j=next((k for k,x in enumerate(a) if x),None)
        if j is not None:
            basis[j]=[x/a[j] for x in a]
    return len(basis)


def sign(x):
    return (x>0)-(x<0)


def coverage(data,keys):
    c=[entry(data,key,0) for key in keys]
    def pair(rows):
        return rank([x[1] for x in rows]),rank([x[1]+[x[0]] for x in rows])
    p,q=pair(c)
    docs={d for key in keys for d in key[1:] if d}
    fail=sum(pair([a for a,key in zip(c,keys) if d not in key[1:]])!=(p,p+1) for d in docs)
    cross=sum(1 for _,d,old in keys if old and old.year!=d.year)
    ok=len(c)>=p+2 and q==p+1 and not fail and (keys[0][0]!='V' or cross>=2)
    result=dict(n=len(c),p=p,q=q,distinct=len({r[0] for r in c}),deleted=len(docs),fail=fail,
                cross=cross,active=int(ok))
    for label,offset in [('low',-1),('high',1)]:
        other=[entry(data,key,offset)[0] for key in keys]
        result[label+'_changes']=sum(sign(y)!=sign(r[0]) for y,r in zip(other,c))
        result[label+'_distinct']=len(set(other))
    return result


def branch(data,tag,year):
    stop=date(year+1,1,1)
    data={d:v for d,v in data.items() if v[0]<datetime.combine(stop,time(),UTC)}
    events=calendar(data,stop)
    out,report=[],[]
    for key,days in sorted(events.items()):
        k,d,old=key
        x,_,upper=entry(data,key,0)
        out.append(dict(branch=tag,channel=k,release=d,previous=old,first=days[0],last=days[-1],
                        days=len(days),signal=x,low=entry(data,key,-1)[0],high=entry(data,key,1)[0],upper=upper))
    for y in range(2015,year+1):
        for j in range(1 if y==year else 4):
            cut=date(y,3*j+1,1)
            prior={d:v for d,v in data.items() if v[0]<datetime.combine(cut,time(),UTC)}
            real=calendar(prior,cut)
            prefix={k:[s for s in v if s<cut] for k,v in events.items() if v[0]<cut}
            if prefix!=real:
                raise ValueError('physical cut')
            for k in 'SVA':
                subset=sorted(key for key in real if key[0]==k)
                report.append(dict(branch=tag,block=str(y) if y==year else f'{y}Q{j+1}',
                    channel=k,**coverage(prior,subset)))
    return report,out


def run(check):
    guard(690,check,690)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue690.py'],check=True)
    data=read((ROOT/'g006/sources/s51b/levels.csv').read_bytes())
    columns=[x for _,_,a,b in data.values() for x in (a,b)]
    assert len(data)==20 and len(columns)==40 and sum(map(len,columns))==660
    assert sum(len(set(x)) for x in columns)==215
    assert [v for x in columns for v in x if v<0]==[-1,-1]
    result=[branch(data,t,y) for t,y in [('full',2016),('T2019',2018)]]
    DIR.mkdir(exist_ok=True)
    for name,pair in zip(['support','events'],zip(*result)):
        rows=pair[0]+pair[1]
        buf=io.StringIO()
        w=csv.DictWriter(buf,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
        path=DIR/(name+'.csv')
        payload=buf.getvalue().encode()
        if check:
            if path.read_bytes()!=payload:
                raise ValueError('repeat')
        else:
            with path.open('xb') as f:
                f.write(payload)
        print(name,len(rows),sha256(payload).hexdigest())


if __name__=='__main__':
    run('--check' in sys.argv)
