"""Family and concentration for the ninth series, by exact journal path."""
import csv
import json
import re
import numpy as np
from k12dev import TEMP,sha
from family import pool
from performance import holm
from audit import sampling
from series09.runner import FOLDER
from series08.summary import review as eighth
from series07.summary import review as seventh
from series06.summary import review as sixth
from series05.summary import review as fifth
from series04.summary import review as fourth
from series03.summary import review as third
from series02.summary import review as previous


def review():
    records={r['id']:r['output'] for r in map(json.loads,(FOLDER/'journal.jsonl').read_text().splitlines())
             if r['state']=='COMPLETE'}
    for row in csv.DictReader((FOLDER/'RESULTS.csv').open()):
        proof=FOLDER/row['verification']
        assert sha(proof)==row['verification_sha256']
        run,check=re.search(r'расчёт (\w+) и проверка (\w+) завершены',proof.read_text()).groups()
        def checked(key,name):
            path=TEMP/key/name
            assert sha(path)==records[key][name]
            return path
        source=checked(run,'summary.json')
        result=json.loads(source.read_text())
        audit=json.loads(checked(check,'audit.json').read_text())
        assert audit['summary']==sha(source) and audit['source']==run
        assert result['number']==377+int(row['round'])
        s=result['scenarios']
        days=np.load(checked(run,'signals.npz'))['days']
        years=days.astype('datetime64[Y]').astype(int)+1970
        with np.load(checked(run,'base.npz')) as b:
            money={}
            for k,book in b.items():
                a=np.zeros(len(days),np.int64)
                np.add.at(a,book['day'],book['net'])
                for r in book[book['sell']>=54]:
                    a[r['day']]-=r['next_net']
                    h=r['sell']//54
                    assert r['future_net'].sum()==r['next_net'] and not r['future_net'][h:].any()
                    a[r['day']+1:r['day']+1+h]+=r['future_net'][:h]
                assert a.sum()==round(s['base']['arms'][k]['net']*100)
                money[k]=a
        for k,r,offset in result['pairs']:
            m=money[k]
            info=s['base']['arms'][k]
            t=s['base']['tests'][k]
            for length in (10,21,42):
                lb,pv=sampling(m-money[r]+round(offset*100000),(years<2019).sum(),length)
                v=t['blocks'][str(length)]
                assert pv==v['p'] and abs(lb/1e5-v['lb'])<1e-10
            yield dict(key=str(result['number'])+k,run=run,audit=check,net=m.sum()/100,
                 both=int(min(info['halves'])>0),no3=(m.sum()-np.sort(m)[-3:].sum())/100,
                 no20=m[years!=2020].sum()/100,joint=s['joint']['arms'][k]['net'],
                 late=s['late']['arms'][k]['net'],adjusted=t['adjusted'],powered=int(t['powered']),
                 p=t['blocks']['21']['p'] if t['powered'] else 1.)


if __name__=='__main__':
    rows=list(review())
    ps=[r['p'] for r in rows]
    from .prior import archived
    import sys
    hist=list(archived())
    if '--full' in sys.argv:
        assert hist==[r['p'] for fn in (previous,third,fourth,fifth,sixth,seventh,eighth) for r in fn()]
    prev=[p for k,p,h in pool()]+hist
    assert len(prev)==963
    for row,v,h in zip(rows,holm(ps),holm(prev+ps)[len(prev):]):
        row.update(series=v,history=h)
    with (FOLDER/'CONCENTRATION.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for part in (rows,rows[-9:]):
        print(len(part),{key:sum(int(r[key]>0) for r in part) for key in ('net','both','no3','no20','joint','late')})
    print(len(prev)+len(ps),min(r['history'] for r in rows))
