from episodes107 import tape,pinned,recover
import sys
import json
import numpy as np
from mixed import a,BASE,HERE


def report(attempt):
    folder = BASE/'107'/attempt
    old = BASE/'85'/'01'
    logs = [json.loads(r) for r in (HERE/'log85.jsonl').read_text().splitlines()]
    assert a.digest(old/'journal.jsonl')==a.digest(HERE/'log85.jsonl')
    for key in ('H','K1'):
        assert a.digest(old/(key+'.npz'))==next(r['output'] for r in logs if r.get('name')==key)
    assert a.digest(HERE/'out85.json')==logs[-1]['result']
    with np.load(old/'K1.npz') as prev,np.load(folder/'K1.npz') as z:
        for k in ('held','orders','fills','P','G','C'):
            np.testing.assert_array_equal(z['main_'+k],prev['main_'+k])
    grid = tape()
    ref = recover(pinned(107,'K1',attempt),grid)
    with np.load(old/'H.npz') as h:
        rival = h['gross']-h['fee']
    info = json.loads((folder/'result.json').read_text())
    first = a.read_dates()<np.datetime64('2019-01-01')
    long = {(j,i):x for j,i,end,x,edge in ref if not edge and end//9-i//9>20}
    print('Закрытые сделки К1 длительнее 20 сессий —',len(long),
          f'с вкладом {sum(long.values()):+.3f}.')
    print()
    print('| Вариант | Совпало покупок | Изменение на совпавших | Упущено на остальных К1 | К H | Просадка портфеля к К0 |')
    print('|---|---|---|---|---|---|')
    for k in 'ABC':
        with np.load(folder/(k+'.npz')) as z:
            if k=='A':
                with np.load(folder/'K1.npz') as q:
                    assert not ((z['main_orders']>0)&~q['state']).any()
            trades = {(j,i):x for j,i,e,x,edge in recover(pinned(107,k,attempt),grid)}
            change = 100*(z['gross']-z['fee']-rival)
        both = trades.keys()&long.keys()
        delta = sum(trades[p]-long[p] for p in both)
        missing = sum(long[p] for p in long.keys()-both)
        dd = info['candidates'][k]['controls']['K0']['metrics_delta']['main']['full']['dd_port']
        print(f'| {k} | {len(both)} | {delta:+.3f} | {missing:+.3f} | '
              f'{change[first].sum():+.3f} / {change[~first].sum():+.3f} | {dd:+.2f} |')


if __name__=='__main__':
    report(sys.argv[1])
