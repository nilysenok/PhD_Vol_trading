"""Concentration and unfilled buy orders from sealed main books."""
import sys
import json
import numpy as np
from s3audit import a,BASE,HERE,table


def detail(n):
    archived = (HERE/f'log{n}.jsonl').read_text()
    events = [json.loads(v) for v in archived.splitlines()]
    folder = BASE/str(n)/events[0]['attempt']
    a.require((folder/'journal.jsonl').read_text()==archived,'log')
    a.require(a.digest(HERE/f'out{n}.json')==events[-1]['result'],'out')
    pins = {v['name']:v['output'] for v in events if v['event']=='PAIR_AGREES'}
    ledger = json.loads((HERE/f'out{n}.json').read_text())['ledger']
    rows = []
    for key in ('K0','K1','A','B','C','H'):
        if key not in pins:
            continue
        path = folder/(key+'.npz')
        a.require(a.digest(path)==pins[key],key)
        with np.load(path) as x:
            w = x['main_held']
            if key=='K1':
                baseline = w
            total = a.PP*(x['main_G']-x['main_C']).sum(0)
            d = ledger[key]['main']
            a.equal(total.sum(),d['total_pp'],key)
            unfilled = int((x['main_orders']>0).sum()-(x['main_fills']>0).sum())
            extended = '—'
            if key not in ('K0','K1') and 'interval_pp' in x:
                hold = w & ~baseline
                gain = x['interval_pp']
                extended = f'{gain[hold].sum():+.3f}'
                a.require(np.isfinite(gain).all(),'interval')
                np.testing.assert_allclose(gain[w].sum(),x['gross'].sum()*100,atol=1e-8,rtol=0)
            top = 100*(1-d['without_top_5_pp']/total.sum())
            rows.append([str(n)+key,d['closed'],d['edge'],unfilled if key!='K0' else '—',
                         a.TICKERS[total.argmax()],round(100*total.max()/total.sum(),2),round(top,2),extended])
    return table(['Вариант','Закрыто','На краю','Без покупки','Лидер','Доля, %','Верхние 5%, %','Продление, п. п.'],rows)


if __name__=='__main__':
    for number in sys.argv[1:]:
        print(detail(int(number)))
