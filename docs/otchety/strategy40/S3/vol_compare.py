import sys
import json
import numpy as np
from mixed import BASE,a


def compare(n,attempt):
    folder = BASE/str(n)/attempt
    m = json.loads((folder/'result.json').read_text())['market']['volume']
    print(f"Пригодность цен по количеству не ниже {min(m['valid'].values()):.4%} на каждом имени.")
    cut = a.read_dates()<np.datetime64('2019-01-01')
    print()
    print('| Вариант | Окна при k и месте | До 2019 к X2 | С 2019 к X2 | Изменено входов по H1 |')
    print('|---|---|---|---|---|')
    for k in 'ABC':
        with np.load(folder/(k+'.npz')) as x,np.load(folder/(k+'2.npz')) as y:
            d = 100*(x['gross']-x['fee']-y['gross']+y['fee'])
            change = np.count_nonzero((x['main_fills']>0)!=(y['main_fills']>0))
        v,t = m['windows'][k]
        print(f'| {k} | {v}/{t} | {d[cut].sum():+.3f} | {d[~cut].sum():+.3f} | {change} |')


if __name__=='__main__':
    compare(int(sys.argv[1]),sys.argv[2])
