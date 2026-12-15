"""K738. Only the common 2014 history enters the replication check."""
from collections import defaultdict
import csv
import io
from hashlib import sha256
import subprocess
import sys
import pandas as pd
from . import queue735 as g
from .screen591 import ROOT,guard,source

DIR=ROOT/'early_735'


def study(table):
    names=table.columns.tolist()
    history=list(g.pairs(table))
    for row in history[:1]+history[-1:]:
        assert list(g.pairs(table.loc[:row[1]]))[-1]==row
    events=[]
    values=[]
    groups=defaultdict(list)
    for d,t,cols in history:
        obs=g.event(*cols[:2])
        groups[obs['k'],obs['m']].append(obs['z'])
        events.append(dict(d=d,next=t,**obs))
        for name,(a,f,r,x) in zip(names,zip(*cols)):
            values.append(dict(d=d,ticker=name,a=a,f=f,r=r,g=x))
    profile=[]
    for scheme,part,p in g.variants(history):
        profile.extend(g.profiles(names,p,scheme,part))
    varying=[z for z in groups.values() if len(set(z))>1]
    summary=[dict(n=len(events),variable=sum(v['lo']<v['hi'] for v in events),
        changed=sum(v['z']!=v['shift'] for v in events),groups=len(varying),rows=sum(map(len,varying)))]
    return dict(pairs=events,values=values,profile=profile,summary=summary)


def run(check):
    guard(735,check,735)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue735.py'],check=True)
    branches=[g.initial(source(str(year)+'-12-31')) for year in (2016,2018)]
    pd.testing.assert_frame_equal(*branches,check_exact=True)
    results=[study(x) for x in branches]
    if results[0]!=results[1]:
        raise ArithmeticError('branches')
    DIR.mkdir(exist_ok=True)
    for key,rows in results[0].items():
        buf=io.StringIO()
        if rows:
            writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        data=buf.getvalue().encode()
        path=DIR/(key+'.csv')
        if check:
            if path.read_bytes()!=data:
                raise ValueError(key)
        else:
            with path.open('xb') as f:
                f.write(data)
        print(key,len(rows),sha256(data).hexdigest())
    print(results[0]['summary'])


if __name__=='__main__':
    run('--check' in sys.argv)
