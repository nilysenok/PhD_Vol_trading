"""Use the stored diagnostic books. No new history query."""
import sys
import numpy as np
from mixed import a,BASE


def report(n,attempt):
    folder = BASE/str(n)/attempt
    def load(name):
        with np.load(folder/(name+'.npz')) as z:
            return 100/17*(z['main_G']-z['main_C'])[-1765:]
    dates = a.read_dates()
    first = dates<np.datetime64('2019-01-01')
    print('| Вариант | К X0 | К X1 | К X2 | Лучший бумаго-день к К0 | Без него |')
    print('|---|---|---|---|---|---|')
    for k in 'ABC':
        rows = []
        for suffix in '012':
            if not (folder/(k+suffix+'.npz')).exists():
                rows.append('—')
                continue
            d = load(k)-load(k+suffix)
            rows.append(f'{d[first].sum():+.3f} / {d[~first].sum():+.3f}')
        delta = load(k)-load('K0')
        t,j = np.unravel_index(delta.argmax(),delta.shape)
        print('|',k,'|',' | '.join(rows),'|',str(dates[t]),a.TICKERS[j],'|',f'{delta.sum()-delta[t,j]:+.3f} |')


if __name__=='__main__':
    report(int(sys.argv[1]),sys.argv[2])
