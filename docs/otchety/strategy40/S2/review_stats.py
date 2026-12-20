"""Checked series ledger without market inputs and without reselecting tests."""
from collections import Counter
import csv
import json
import numpy as np
from k12dev import TEMP,HERE,sha
from family import pool


def ledger():
    proof={r['id']:r['output'] for r in map(json.loads,(HERE/'journal.jsonl').read_text().splitlines())
           if r['state']=='COMPLETE'}
    adj={k:h for k,p,h in pool()}
    for line in csv.DictReader((HERE/'CONCENTRATION.csv').open()):
        n,k,run=line['round'],line['arm'],line['run']
        path=TEMP/run/'summary.json'
        assert sha(path)==proof[run][path.name]
        data=json.loads(path.read_text())
        s=data['scenarios']
        a=s['base']['arms'][k]
        t=s['base']['tests'][k]
        goals=[a['sharpe']>=1.98,a['annual_pct']>=4.4,a['drawdown_pct']<=4.8,a['positive_pct']>=58.8]
        assert goals==t['goals'] and int(line['net_kopecks'])==round(a['net']*100)
        fields='sharpe annual_pct drawdown_pct positive_pct exposure_pct gross fee impact net'.split()
        yield dict(key=n+k,decision=data['decision'],powered=int(t['powered']),goals=sum(goals),
                   **{f:round(a[f],7) for f in fields},days=a['coverage']['dates'],fills=a['coverage']['n'],
                   over_in=a['over_buy'],over_out=a['over_sell'],base_halves=int(min(a['halves'])>0),
                   b7_halves=int(min(s['b7']['arms'][k]['halves'])>0),
                   joint_halves=int(min(s['joint']['arms'][k]['halves'])>0),
                   **{f:s[f]['arms'][k]['net'] for f in ('b7','b12','late','joint')},
                   without3=int(line['no_top3_kopecks'])/100,without20=int(line['no_2020_kopecks'])/100,
                   raw21=t['blocks']['21']['p'],holm=t['adjusted'],family=adj[n+k],
                   per_10k=round(10000*a['net']/max(1,a['turnover']*1e7),5),
                   report='REPORT'+n+'.md')


if __name__=='__main__':
    rows=list(ledger())
    assert len(rows)==120 and len({r['key'] for r in rows})==120
    with (HERE/'SERIES.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(Counter(r['decision'] for r in rows[::3]))
    for k in ('powered','gross','net','b7','b12','late','joint','base_halves','b7_halves',
              'joint_halves','without3','without20'):
        print(k,sum(r[k]>0 for r in rows))
    for k,lim in [('sharpe',1.98),('annual_pct',4.4),('drawdown_pct',4.8),('positive_pct',58.8)]:
        print(k,sum((r[k]<=lim if k=='drawdown_pct' else r[k]>=lim) for r in rows),
              max((r[k],r['key']) for r in rows))
    print('best',[(r['key'],r['goals']) for r in rows if r['goals']>1])
    print('underpowered',[r['key'] for r in rows if not r['powered']])
    print('small p',[(r['key'],r['raw21'],r['holm']) for r in rows if r['raw21']<.05])
    for n in range(58,98):
        print(n,*[round(r['net']/1000,1) for r in rows if r['key'][:-1]==str(n)])
