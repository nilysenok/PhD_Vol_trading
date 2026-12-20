"""Family and concentration for the tenth series, by exact journal path."""
import csv
import json
import re
import numpy as np
from k12dev import TEMP,sha
from family import pool
from performance import holm
from audit import sampling
from .access import FOLDER
from .prior import archived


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
        assert result['number']==417+int(row['round'])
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


def expanded(rows):
    starts={a['id']:a for a in map(json.loads,(FOLDER/'journal.jsonl').read_text().splitlines())
            if a['state']=='START'}
    for i,r in enumerate(csv.DictReader((FOLDER/'RESULTS.csv').open())):
        n=i+418
        batch={v['key'][-1]:v for v in rows[i*3:i*3+3]}
        run=batch['A']['run']
        screen=starts[run]['prior']['screen']['id']
        source=FOLDER/f'OUTCOMES{n}.csv'
        plan=FOLDER/f'VIEWS{n}.csv'
        assert sha(plan)==starts[run]['code'][plan.name]
        assert sha(FOLDER/r['report'])==r['report_sha256'] and sha(source) in (FOLDER/r['report']).read_text()
        tests=json.loads((TEMP/run/'summary.json').read_text())['scenarios']['base']['tests']
        count=0
        plans,results=[list(csv.DictReader(f.open())) for f in (plan,source)]
        assert len(plans)==len(results)==starts[run]["views"]
        for seq,out in zip(plans,results):
            assert out['id']==seq['id'] and out['family']==seq['family']
            assert out['attempt']==dict(screen=screen,run=run)[seq['role']]
            a,b=out['before_2019'],out['since_2019']
            state='incomplete' if not (a and b) else 'positive' if min(float(a),float(b))>0 else 'failed'
            assert out['joint_sign']==state
            primary=seq['family']=='primary'
            if primary or seq['metric'].startswith('block'):
                key=seq['target'][0]
                length='21' if primary else seq['metric'][5:]
                t=tests[key]
                assert float(out['p_raw'])==t['blocks'][length]['p']
                assert float(out['p_upper'])==(float(out['p_raw']) if t['powered'] else 1.)
                if primary:
                    assert batch[key]['p']==float(out['p_upper'])
                    count+=1
            else:
                assert not out['p_raw'] and float(out['p_upper'])==1.
            yield out
        assert count==3


def write(rows,name,prev):
    col='p' if name=='CONCENTRATION' else 'p_upper'
    ps=[float(r[col]) for r in rows]
    m=len(prev)+len(rows)
    for row,v,h,p in zip(rows,holm(ps),holm(prev+ps)[len(prev):],ps):
        row.update(series=v,history=h,bonferroni=min(1.,m*p))
    with (FOLDER/(name+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(name,len(rows),m,m/20001,min(ps),min(r['series'] for r in rows),min(r['history'] for r in rows))


if __name__=='__main__':
    rows=list(review())
    ext=list(expanded(rows))
    assert len({r['id'] for r in ext})==len(ext)
    prev=[p for k,p,h in pool()]+list(archived())
    assert len(prev)==1083
    write(rows,'CONCENTRATION',prev)
    write(ext,'EXTENDED',prev)
    from collections import Counter
    print(Counter(r['joint_sign'] for r in ext),sum(not r['p_raw'] for r in ext))
    for part in (rows,rows[-9:]):
        print(len(part),{key:sum(int(r[key]>0) for r in part) for key in ('powered','net','both','no3','no20','joint','late')})
