"""Half-window portfolio drawdown on the constant nominal."""
import numpy as np
from diagnose import a, BASE, HALVES
import sys


def report(n,attempt):
    dates = a.read_dates()
    print('| Книга | Вклад до 2019 | Вклад с 2019 | Просадка до 2019 | Просадка с 2019 |')
    print('|---|---|---|---|---|')
    for key in ('K0','A','A2','B','B2','C','C2'):
        with np.load(BASE/str(n)/attempt/(key+'.npz')) as z:
            net = 100*(z['gross']-z['fee'])
        cum = [np.cumsum(net[a.rubrics(dates)[label]]) for label in HALVES]
        values = [x[-1] for x in cum]+[(x-np.maximum.accumulate(x)).min() for x in cum]
        print('|',key,'|',' | '.join(f'{v:+.3f}' for v in values),'|')


if __name__=='__main__':
    report(int(sys.argv[1]),sys.argv[2])
