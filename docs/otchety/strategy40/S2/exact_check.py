"""Audit the recorded block tests purely from path-pinned integer books."""
import csv
import json
import re
import numpy as np
from k12dev import TEMP,HERE,sha
from audit import sampling
from performance import money_bootstrap

journal={r['id']:r for r in map(json.loads,(HERE/'journal.jsonl').read_text().splitlines())
         if r['state']=='COMPLETE'}
checks=0
diffs=[]
for row in csv.DictReader((HERE/'RESULTS.csv').open()):
    proof=HERE/row['verification']
    assert sha(proof)==row['verification_sha256']
    run=re.search(r'расчёт (\w+) и проверка',proof.read_text())[1]
    root=TEMP/run
    for f in ('base.npz','summary.json'):
        assert sha(root/f)==journal[run]['output'][f]
    result=json.loads((root/'summary.json').read_text())
    with np.load(root/'base.npz') as data:
        for a,b,offset in result['pairs']:
            x=np.zeros(1709,dtype=np.int64)
            for name,sign in ((a,1),(b,-1)):
                rows=data[name]
                np.add.at(x,rows['day'],rows['net']*sign)
                if run.startswith('r76'):
                    carry=rows[rows['sell']>=54]
                    np.add.at(x,carry['day'],-sign*carry['next_net'])
                    np.add.at(x,carry['day']+1,sign*carry['next_net'])
            for k in (21,10,42):
                checks+=1
                lb,pv=sampling(x+round(offset*100000),952,k)
                current=money_bootstrap(x,float(offset),952,k,10_000_000)
                assert pv==current['p'] and lb/100000==current['lb']
                old=result['scenarios']['base']['tests'][a]['blocks'][str(k)]
                assert abs(old['lb']-current['lb'])<1e-10
                if old['p']!=pv:
                    diffs.append((run,a,k,old['p'],pv))
print(checks,diffs)
