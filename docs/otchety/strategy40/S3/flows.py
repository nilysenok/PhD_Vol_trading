import sys
import numpy as np
from diagnose import BASE,HALVES,a


def totals(n,attempt):
    folder = BASE/str(n)/attempt
    dates = a.read_dates()
    ref = None
    print('| Книга | Между сессиями | Внутри | Выплаты | Расходы | К К0 до 2019 | К К0 с 2019 |')
    print('|---|---|---|---|---|---|---|')
    for key in ('K0','K1','A','B','C','A2','B2','C2'):
        with np.load(folder/(key+'.npz')) as z:
            gross = z['night']+z['intra']+z['payout']
            a.equal(gross,z['main_G'][-len(dates):].mean(1),key)
            net = gross-z['fee']
            if ref is None:
                ref = net
            vals = [100*z[field].sum() for field in ('night','intra','payout','fee')]
            vals.extend(100*(net-ref)[a.rubrics(dates)[label]].sum() for label in HALVES)
            print('|',key,'|',' | '.join(f'{v:+.3f}' for v in vals),'|')


if __name__=='__main__':
    totals(int(sys.argv[1]),sys.argv[2])
