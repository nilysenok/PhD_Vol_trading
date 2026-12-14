"""Only generated frames for CHECK. Archive audit reads no V or market inputs."""
import hashlib
import tempfile
import json
import csv
from pathlib import Path
import numpy as np
import pandas as pd
from reference39 import (D, bounded, ROLES, bindings, stage, run, require, verify_table, file_sha,
                         canonical, WINDOW)
from c104_artifacts import verify_completion
from c104_registry import HEADER


def audit(root,folder,role,proof):
    meta = json.loads((root/'provenance.json').read_text())
    require(meta['provenance']==dict(role=role,proof=proof),'binding')
    log = (root/'lifecycle.jsonl').read_bytes()
    events = list(map(json.loads,log.splitlines()))
    digest = hashlib.sha256(canonical(meta['provenance']).encode()).hexdigest()
    require(digest==meta['provenance_sha256'] and all(e['provenance_sha256']==digest and
            e['run_id']==meta['run_id'] for e in events),'run digest')
    require(events[0]['status']=='RUN_START' and events[-1]['status']=='RUN_SUCCESS' and
            events[-1]['result_sha256']==file_sha(root/'result.json'),'run links')
    verify_completion(root,log,events,True)
    items = json.loads((root/'result.json').read_text())
    require(len(items)==39 and len(events)==80,'39 pairs')
    for s in ('S5','S6'):
        path = folder/f'prosmotry_r39_{role}_{s}.csv'
        header,*lines = list(csv.reader(path.open()))
        require(header==HEADER and all(len(l)==8 for l in lines),'CSV header')
        starts = [e for e in events if e['status']=='START' and e['strategy']==s]
        require(len(lines)==len(starts),'CSV')
        for i,(l,e) in enumerate(zip(lines,starts),1):
            require(int(l[0])==i and l[1]==f"R39-{e['name']}; START; "+canonical(e),'registration')
    for i,(r,item) in enumerate(zip(proof['records'],items),1):
        a,b = events[2*i-1:2*i+1]
        path = root/str(i)/'manifest.json'
        require(all(a[k]==b[k] for k in ('name','strategy','attempt_id')),'ID')
        require(set(item['tables'])=={'days','returns','positions'} and
                all(data['path']==f'{i}/{k}.parquet' for k,data in item['tables'].items()),'path')
        require(item==json.loads(path.read_text()) and b['manifest_sha256']==file_sha(path)
                and item['start']==a and a['name']==r['nomer'] and a['strategy']==r['strategiya']
                and a['status']=='START' and b['status']=='SUCCESS' and a['attempt_id']==b['attempt_id']
                and a['run_id']==meta['run_id'] and item['operation']==r['hash'],'manifest')
    return items


def compare(roots,folder):
    proof = bindings()
    records = [audit(root,folder,role,proof) for role,root in zip(ROLES,roots)]
    worst = 0.
    for left,right in zip(*records):
        require(left['market']==right['market'],'input')
        for key in ['days','returns','positions']:
            a,b = [verify_table(root,item['tables'][key]) for root,item in zip(roots,[left,right])]
            if key=='positions':
                pd.testing.assert_frame_equal(a,b,check_exact=True)
                continue
            idx = ['date'] if key=='returns' else ['ticker','den']
            pd.testing.assert_frame_equal(a[idx],b[idx],check_exact=True)
            a,b = (x.drop(columns=idx).sort_index(axis=1) for x in (a,b))
            require(a.columns.equals(b.columns),'fields')
            delta = np.abs(a.to_numpy(float)-b.to_numpy(float))
            require((delta<=2e-12).all(),'parity '+key)
            worst = max(worst,float(delta.max()))
    return dict(pairs=39,delta=worst,sha=[file_sha(p/'completion.json') for p in roots])


def generated(tf):
    dates = pd.bdate_range('2014-11-03','2015-02-13')
    t = pd.DatetimeIndex([d+pd.Timedelta(minutes=m) for d in dates
                          for m in range(600,1140,60 if tf=='H1' else 10)])
    rng = np.random.default_rng(39)
    frames = []
    for ticker in D.BUMAGI:
        p = 100+np.cumsum(rng.normal(0,.1,len(t)))
        frames.append(pd.DataFrame(dict(ticker=ticker,vremya=t,open=p,close=p+.01,high=p+.05,
                                        low=p-.05,volume=rng.integers(1,1000,len(t)).astype(float))))
    rate = pd.Series(.10,index=pd.date_range(dates[0],WINDOW[1]))
    return D.sobrat_rynok(pd.concat(frames,ignore_index=True),pd.Series(100.,index=dates),
                          rate,tf,'razrabotka',WINDOW[1],indeks=pd.Series(100.,index=t))


def check():
    try:
        run('author','')
    except PermissionError:
        pass
    else:
        raise AssertionError('missing GO accepted')
    m = generated('H1')
    for field,value in [('rezhim','proverka'),('konec',pd.Timestamp('2022-01-01')),
                        ('dni',pd.DatetimeIndex(['2022-01-01']))]:
        try:
            bounded(dict(m,**{field:value}),'H1')
        except ValueError:
            pass
        else:
            raise AssertionError('foreign frame')
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        roots = [folder/r for r in ROLES]
        proof = bindings()
        for root,role in zip(roots,ROLES):
            stage(role,root,folder,generated,proof)
        print(compare(roots,folder))
        with (roots[0]/'result.json').open('a') as f:
            f.write(' ')
        try:
            compare(roots,folder)
        except ValueError:
            pass
        else:
            raise AssertionError('corruption')
        elsewhere = folder/'error'
        elsewhere.mkdir()
        def bad(tf):
            raise ValueError('injected')
        try:
            stage('author',elsewhere/'out',elsewhere,bad,proof)
        except ValueError as e:
            assert str(e)=='injected'
        log = (elsewhere/'out/lifecycle.jsonl').read_text()
        assert [json.loads(l)['status'] for l in log.splitlines()]==['RUN_START','START','ERROR']
        assert bindings()==proof
        print('R39 GENERATED PASS')


if __name__=='__main__':
    check()
