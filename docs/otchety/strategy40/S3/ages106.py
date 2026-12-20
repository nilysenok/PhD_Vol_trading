import numpy as np
import sys
from mixed import BASE


def report(attempt):
    folder = BASE/'106'/attempt
    with np.load(folder/'K1.npz') as z:
        k,v,right = z['state'],z['valid'],z['rights']
    print('| Вариант | Эпизоды при праве | С покупкой | Без покупки | Покупок | Возраст, медиана | 90-й процентиль |')
    print('|---|---|---|---|---|---|---|')
    for key in ('K1','A','A2','B','B2','C','C2'):
        with np.load(folder/(key+'.npz')) as z:
            buys = z['main_fills']>0
            ordered = z['main_orders']>0
        ages = []
        total = got = 0
        for j in range(17):
            t = np.flatnonzero(v[:,j])
            ids = np.cumsum(np.diff(k[t,j].astype(int),prepend=0)>0)
            active = k[t,j]&right[t,j]
            b = buys[t,j]
            age = np.arange(len(t))-np.maximum.accumulate(np.where(k[t,j],-1,np.arange(len(t))))-1
            ii = np.where(ordered[t,j])[0]
            target = t[ii]+1+(t[ii]%9!=8)
            decision = dict(zip(target,ii))
            start = np.array([decision[bar] for bar in t[b]],int)
            assert k[t[start],j].all() and right[t[start],j].all()
            ages.extend((age[start]+np.flatnonzero(b)-start).tolist())
            total += len(np.unique(ids[active]))
            got += len(np.unique(ids[start]))
        print(f'| {key} | {total} | {got} | {total-got} | {len(ages)} | '
              f'{np.median(ages):.1f} | {np.quantile(ages,.9):.1f} |')


if __name__=='__main__':
    report(sys.argv[1])
