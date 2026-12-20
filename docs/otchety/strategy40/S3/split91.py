import numpy as np
from diagnose import a, BASE


def report():
    dates = a.read_dates()
    folder = BASE/'91/01'
    with np.load(folder/'K1.npz') as z:
        base = z['trades']
    print('| Вариант | Упущено прибыли по частям | Сохранено убытка по частям |')
    print('|---|---|---|')
    for key in 'ABC':
        with np.load(folder/(key+'.npz')) as z:
            delta = z['trades'][:,3]-base[:,3]
            early = dates[(base[:,1]//9).astype(int)-144]<np.datetime64('2019-01-01')
            print('|',key,'|',' | '.join(' / '.join(f'{maxima[mask].sum():.3f}' for mask in (early,~early))
                         for maxima in (np.maximum(-delta,0),np.maximum(delta,0))),'|')


if __name__=='__main__':
    report()
