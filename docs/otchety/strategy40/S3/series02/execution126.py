"""Measure cash left uninvested and turnover discrepancies after completion."""
from s3audit import HERE,BASE,a,table
import json
import sys
import numpy as np


def evaluate(n):
    archived = (HERE/f'log{n}.jsonl').read_text()
    events = list(map(json.loads,archived.splitlines()))
    folder = BASE/str(n)/events[0]['attempt']
    a.require((folder/'journal.jsonl').read_text()==archived and events[-1]['event']=='COMPLETE','log')
    pins = {v['name']:v['output'] for v in events if v['event']=='PAIR_AGREES'}
    rows = []
    for key in pins:
        path = folder/(key+'.npz')
        a.require(a.digest(path)==pins[key],key)
        with np.load(path) as x:
            w = x['main_weight'] if 'main_weight' in x.files else x['main_held'].astype(float)
            change = np.diff(w,axis=0,prepend=0.)
            buy,sell = change>0,change<0
            flow = np.nan_to_num(x['turnover'],nan=0.)/1e6
            count = int((x['main_fills']>0).sum())
            rows.append([key,count,buy.sum()-count,np.sum(sell&(w>0)),
                         round(change[buy].sum(),3),round(-change[sell].sum(),3),
                         round(count-change[buy].sum(),3),np.sum(change>flow),np.sum(-change>flow)])
    return table(['Книга','Входы','Доборы','Частичные продажи','Куплено','Продано','Недобор',
                  'Выше VC покупок','Выше VC продаж'],rows)


if __name__=='__main__':
    print(evaluate(int(sys.argv[1])))
