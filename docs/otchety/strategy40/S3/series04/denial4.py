"""Audit capacity refusals by timing, and distinguish them from other expired requests."""
from read4 import load,np,table,a,sys


def show(n):
    x=load(n,fields=['rights','main_reasons']+[case+'_'+f for case in ('main','entry','exit','both')
        for f in ('held','denied','fills','rights','orders')])
    dates=a.read_dates()
    rows=[]
    for k in 'ABCDEF':
        b=x[k]
        totals=[]
        for case in (('main','entry','exit','both') if k in 'ABC' else ('main',)):
            missing=b[case+'_denied']
            held=b[case+'_held']
            rights=b[case+'_rights']
            filled=b[case+'_fills']
            for t,j in np.argwhere(missing):
                assert held[t].sum()==3 and not held[t,j] and rights[t,j] and not filled[t,j]
            diff=(b[case+'_orders']>0).sum()-(filled>0).sum()
            assert 0<=missing.sum()<=diff
            totals.append(str(missing.sum()))
        outside=(b['main_fills']>0)&~x['H']['rights']
        for h in ('h1','h2'):
            m=a.rubrics(dates)[h]
            reasons=b['main_reasons'][-len(m):][m]
            opens=outside[-9*len(m):][m.repeat(9)]
            rows.append([k,h,*(int((reasons==v).sum()) for v in (1,2,3,4,5)),
                opens.sum(),len(set(dates[m][opens.reshape(-1,9,17).any((1,2))].astype('datetime64[M]'))),
                '/'.join(totals)])
    print(table(['Книга','Часть','1','2','3','4','5','Вне H','Месяцы',
                 'Лимит за весь период по исполнениям'],rows))


if __name__=='__main__':
    show(int(sys.argv[1]))
