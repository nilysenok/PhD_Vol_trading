"""One registered development round. Execute, reconstruct and publish separately."""
import csv
from importlib import import_module
import json
import sys
import numpy as np

from k12dev import TEMP,attempt,panel,sha,write
from series02.reference import FOLDER,read

SHARED=['book.py','experiment.py','performance.py','audit.py','check_signals.py','check_later.py',
        'check_more.py','market.py','limit_order.py','publish_s2.py','PROTOCOL.md']


def sources(n):
    return [f'CARD{n}.md','ANALYSIS.md','runner.py','reference.py','daily.py','verify.py',
            f'rules{n}.py','test_daily.py',*(['verify_more.py'] if n>=119 else []),
            *(['verify_final.py'] if n>=136 else []),*['../'+x for x in SHARED]]


def breakdown(output,data,p):
    live,ref=read(p.days)
    info={}
    with np.load(output/'base.npz') as books:
        for k,b in books.items():
            a=data['scenarios']['base']['arms'][k]
            net=np.zeros(len(live),np.int64)
            active=np.zeros(len(live),bool)
            np.add.at(net,b['day'],b['net'])
            active[b['day'][b['q']>0]]=True
            c=b[b['sell']>=54]
            np.add.at(net,c['day'],-c['next_net'])
            np.add.at(net,c['day']+1,c['next_net'])
            active[c['day']+1]=True
            assert net.sum()==round(a['net']*100)
            common=active&live
            own=active&~live
            info[k]=dict(dates=common.sum(),net=net[common].sum()/100,bi=ref[common].sum(),
                         additional=own.sum(),outside=net[own].sum()/100,
                         bi_only=ref[live&~active].sum(),empty=(~active&~live).sum())
    data['attribution']=info
    data['reference_sha']=sha(TEMP/'calendar02a'/'reference.npz')
    write(output/'summary.json',data)


def check_extra(output,n):
    details=json.loads((output/'audit.json').read_text())
    root=TEMP/details['source']
    s=json.loads((root/'summary.json').read_text())
    assert s['number']==n and sha(TEMP/'calendar02a'/'reference.npz')==s['reference_sha']
    import pandas as pd
    days=pd.DatetimeIndex(np.load(root/'signals.npz')['days'])
    live,ref=read(days)
    with np.load(root/'base.npz') as books:
        for k,row in s['attribution'].items():
            b=books[k]
            cash=pd.Series(b['net']/100,index=b['day'])
            dates=set(b['day'][b['q']>0])
            carry=b[b['sell']>=54]
            if len(carry):
                dates.update(carry['day']+1)
                legs=pd.Series(carry['next_net']/100,index=carry['day'])
                cash=pd.concat([cash,-legs,legs.set_axis(legs.index+1)])
            common=dates.intersection(np.flatnonzero(live))
            assert len(common)==row['dates'] and len(dates-common)==row['additional']
            assert abs(sum(ref[d] for d in common)-row['bi'])<1e-6
            assert abs(cash[cash.index.isin(common)].sum()-row['net'])<1e-6
            assert abs(cash[cash.index.isin(dates-common)].sum()-row['outside'])<1e-6


def main(action,n,name,other=None):
    if action=='publish':
        from publish_s2 import publish
        publish(name,other,sys.stdin.read(),FOLDER,98)
        return
    assert 98<=n<=137 and action in ('run','audit')
    files=sources(n)
    module=import_module(f'series02.rules{n}')
    files+=list(getattr(module,'FILES',()))
    with attempt(other if action=='audit' else name,files,FOLDER) as output:
        if action=='run':
            from experiment import calculate
            p=panel()
            d=calculate(p,module,output,n)
            breakdown(output,d,p)
            print(d['decision'])
            for k,t in d['scenarios']['base']['tests'].items():
                print(k,t['different'],[a for a,v in t['checks'].items() if not v])
        else:
            from audit import audit
            if n>=136:
                from series02 import verify_final as verify
            elif n>=119:
                from series02 import verify_more as verify
            else:
                from series02 import verify
            audit(name,output,FOLDER,verify)
            check_extra(output,n)


if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]),*sys.argv[3:])
