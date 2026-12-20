import numpy as np
from diagnose import a, BASE, HALVES
import sys


def report(n,attempt):
    folder = BASE/str(n)/attempt
    dates = a.read_dates()
    new = np.r_[True,np.diff(dates.astype('datetime64[M]').astype(int))>0]
    def get(name):
        with np.load(folder/(name+'.npz')) as z:
            rights = z['rights'][-len(dates):]
            assert not (np.any(rights[1:]!=rights[:-1],axis=1)&~new[1:]).any()
            assert rights.sum(1).max()<=3
            for prefix in ('main','entry','exit','both'):
                if prefix+'_fills' in z:
                    buys = z[prefix+'_fills'][-len(dates)*9:]>0
                    assert not (buys&~np.repeat(rights,9,axis=0)).any()
            return rights[new],z['gross']-z['fee']
    base,x = get('K0')
    print('| Вариант | Месяцы с заменой | Получено мест | Утрачено мест | Месяцы смены по ничьей | X2 к К0 по частям |')
    print('|---|---|---|---|---|---|')
    for k in 'ABC':
        r,_ = get(k)
        t,y = get(k+'2')
        delta = [100*(y-x)[a.rubrics(dates)[label]].sum() for label in HALVES]
        print('|',k,'|',(r!=base).any(1).sum(),'|',(r&~base).sum(),'|',(~r&base).sum(),
              '|',(r!=t).any(1).sum(),'|',' / '.join(f'{v:+.3f}' for v in delta),'|')


if __name__=='__main__':
    report(int(sys.argv[1]),sys.argv[2])
