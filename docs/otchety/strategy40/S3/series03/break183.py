"""Disjoint proposed triples, measured from dated rankings and corroborated by D."""
import numpy as np
from read3 import load,table,a,describe
import contextlib
import io


def show():
    dates = a.read_dates()
    book = load(183,fields=['main_reasons','rights','ranking'])
    b = book['D']
    r = b['rights'][::9][-len(dates):]
    last = set()
    changed = np.zeros(len(r),bool)
    for i in np.flatnonzero(b['ranking']):
        names = set(np.flatnonzero(r[i]))
        changed[i] = len(last|names)==6
        last = names
    np.testing.assert_array_equal(changed,((b['main_reasons'][-len(r):]==1).sum(1)==3))
    rows = []
    for h in ('h1','h2'):
        m = a.rubrics(dates)[h]
        cells = [book[k]['main_reasons'][-len(r):][m] for k in 'ABCF']
        rows.append([h,changed[m].sum(),len(set(dates[m&changed].astype('datetime64[M]'))),
                     *[(x!=0).any(1).sum() for x in cells]])
    print(table(['Часть','Разрывы','Месяцы','Возврат A','Согласование B','Защита C','Защита F'],rows))
    print()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        describe(183,'E,D,D')
    print('\n'.join(out.getvalue().split('\n\n')[0].splitlines()[:2]))
    for line in out.getvalue().splitlines():
        terms = line.split(' | ')
        if len(terms)==12 and terms[2] in ('D','E'):
            print(line)
    print()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        describe(183,'D,E,E')
    print('\n'.join(out.getvalue().split('\n\n')[0].splitlines()[:2]))
    for line in out.getvalue().splitlines():
        if line.startswith('| C | h') and ' | E | ' in line:
            print(line)


if __name__=='__main__':
    show()
