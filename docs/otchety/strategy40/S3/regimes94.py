from mixed import BASE
import numpy as np


def effects(n,attempt):
    folder = BASE/str(n)/attempt
    def read(key):
        with np.load(folder/(key+'.npz')) as z:
            return 100*(z['gross']-z['fee'])
    with np.load(folder/'P.npz') as z:
        p = z['gate'][-1765*9::9,0]
        valid = np.convolve(~z['aligned'],np.ones(21),mode='full')[:len(p)]==0
        # The warmup is outside aligned. Use complete observation histories.
        valid[:20] = False
    from mixed import a
    first = a.read_dates()<np.datetime64('2019-01-01')
    print('| Книга | Рост к К1 | Без роста к К1 | Прочие к К1 | К P до 2019 | К P с 2019 |')
    print('|---|---|---|---|---|---|')
    for k in 'ABC':
        d = read(k)-read('K1')
        v = read(k)-read('P')
        print('|',k,'|',' | '.join(f'{x:+.3f}' for x in (
            d[valid&p].sum(),d[valid&~p].sum(),d[~valid].sum(),v[first].sum(),v[~first].sum())),'|')


if __name__=='__main__':
    effects(94,'01')
