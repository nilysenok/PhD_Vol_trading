"""Static provenance, without opening experiments or market data."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def index():
    for s in range(1,10):
        folder=ROOT if s==1 else ROOT/f'series{s:02d}'
        plan=list(csv.DictReader((folder/'PLAN.csv').open()))
        results=list(csv.DictReader((folder/'RESULTS.csv').open()))
        assert len(plan)==len(results)==40
        records=list(map(json.loads,(folder/'journal.jsonl').open()))
        for i,(p,r) in enumerate(zip(plan,results),1):
            n=57+(s-1)*40+i
            assert p['round']==r['round']==str(i)
            assert digest(folder/'PLAN.csv')==r['plan_sha256']
            for name in ['report','verification']:
                assert digest(folder/r[name])==r[name+'_sha256']
            proof=(folder/r['verification']).read_text()
            run,v=re.search(r'расчёт (\w+) и проверка (\w+) завершены',proof).groups()
            def start(key):
                a,b=[item for item in records if item['id']==key]
                assert (a['state'],b['state'])==('START','COMPLETE')
                return a
            code=start(run)['code']
            assert start(run)['inputs']==start(v)['inputs']
            assert sorted(start(run)['inputs'])==['bars_10m.parquet','s2_rates.csv']
            assert code['PLAN.csv']==r['plan_sha256']
            card=f'CARD{n}'+('v2' if n in [58,72] else '')+'.md'
            rule=f'rules{n}.py'
            assert card in code and rule in code
            yield dict(number=n,series=s,row=i,question=p['question'],folder=str(folder.relative_to(ROOT)),
                       card=card,rule=rule,rule_sha256=code[rule],run=run,audit=v,
                       index_loaded=int(n>=67),lagged_rights=int(n in [65,110,157]),
                       bi_calendar=int(n>=98),decision=r['decision'])


if __name__=='__main__':
    rows=list(index())
    writer=csv.DictWriter(sys.stdout,fieldnames=rows[0].keys(),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
