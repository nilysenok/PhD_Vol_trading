"""Attribute the change in trade net income by issuer and purchase opening."""
from s3audit import a,BASE,HERE,table
import sys
import json
import numpy as np


def difference(n):
    events = [json.loads(v) for v in (HERE/f'log{n}.jsonl').read_text().splitlines()]
    folder = BASE/str(n)/events[0]['attempt']
    pins = {v['name']:v['output'] for v in events if v['event']=='PAIR_AGREES'}
    def read(key):
        path = folder/(key+'.npz')
        a.require(a.digest(path)==pins[key],key)
        with np.load(path) as x:
            trades = x['trades']
            money = {(j,start):v for j,start,end,v,edge in trades}
            a.require(len(money)==len(trades),'trade identity')
            np.testing.assert_allclose(sum(money.values()),100*(x['gross']-x['fee']).sum(),rtol=0,atol=1e-8)
            return money
    rows = []
    for key in 'ABC':
        left = read(key)
        for ref in ('K1','H'):
            if ref not in pins:
                continue
            right = read(ref)
            added = left.keys()-right.keys()
            skipped = right.keys()-left.keys()
            joint = left.keys() & right.keys()
            more = sum(left[k] for k in added)
            less = sum(right[k] for k in skipped)
            common = sum(left[k]-right[k] for k in joint)
            rows.append([key,ref,len(added),round(more,3),len(skipped),round(less,3),round(more-less,3),round(common,3)])
    return table(['Идея','Контроль','Новые','Вклад','Нет входа','Пропущено','Разность замен','Общие входы'],rows)


if __name__=='__main__':
    print(difference(int(sys.argv[1])))
