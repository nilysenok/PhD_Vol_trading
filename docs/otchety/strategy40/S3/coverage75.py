"""Calendar and stress contrast of the 75 sensitivity books."""
from matrix import a, observations
from diagnose import BASE,HALVES
import numpy as np


def coverage():
    dates = a.read_dates()
    seen = observations(dates).reshape(-1,9,17)[-len(dates):]
    print('| Бумага | H1 | Дней с H1 | Полных дней | Дней с 14 и 18 |')
    print('|---|---|---|---|---|')
    for j,k in enumerate(a.TICKERS):
        m = seen[:,:,j]
        print('|',k,'|',m.sum(),'|',m.any(1).sum(),'|',m.all(1).sum(),'|',m[:,[4,8]].all(1).sum(),'|')
    def book(k):
        with np.load(BASE/'75/01'/(k+'.npz')) as z:
            return (z['main_G']-z['main_C'])[-len(dates):]
    print()
    for k in ('A2','B2','C2'):
        diff = book(k)-book('K0')
        pair = [a.PP*diff[a.rubrics(dates)[label]].sum() for label in HALVES]
        print(f'* {k} к К0 за две части {pair[0]:+.3f} / {pair[1]:+.3f} п. п.')


if __name__=='__main__':
    coverage()
