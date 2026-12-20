"""Count each stage and reconcile the independent controls against sealed books."""
import numpy as np
from read3 import load,table,a,describe
import contextlib
import io


def show():
    b=load(189,fields=['main_reasons','rights','ranking']+[t+'_'+k for t in
                ('main','entry','exit','both') for k in ('orders','fills','held')])
    dates=a.read_dates()
    denied=b['B']['main_reasons']==2
    assert not (denied&~b['B']['rights'][::9]).any()
    for t in ('main','entry','exit','both'):
        for k in ('orders','fills'):
            assert not (b['B'][t+'_'+k][denied.repeat(9,0)]>0).any()
    rows=[]
    for k in 'ABCDEFGIJ':
        for h in ('h1','h2'):
            m=a.rubrics(dates)[h]
            x=b[k]['main_reasons'][-len(dates):][m]
            counts=','.join(str(v)+' → '+str((x==v).sum()) for v in np.unique(x) if v)
            held=b[k]['main_held'][::9][-len(dates):][m]
            rows.append([k,h,counts or '—',int(((x==2)&held).sum()),
                         int((~b[k]['rights'][::9][-len(dates):][m].any(1)).sum())])
    print(table(['Книга','Часть','Код → число','Под запретом покупок с позицией','Нет прав, дней'],rows))
    out=io.StringIO()
    with contextlib.redirect_stdout(out):
        describe(189,'G,I,J')
    data=out.getvalue().split('\n\n')
    print()
    print('\n'.join(data[0].splitlines()[:2]))
    for line in data[0].splitlines():
        terms=line.split(' | ')
        if len(terms)==12 and terms[2] in ('G','I','J'):
            print(line)
    print()
    print(data[2])


if __name__=='__main__':
    show()
