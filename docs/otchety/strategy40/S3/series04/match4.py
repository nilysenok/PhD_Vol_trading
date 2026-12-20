"""Matched releases, every requested pair and the invariant passive extension D."""
from cycles4 import trace,load,table,a,np,sys


def show(n,refs='DEF,DEF,DEF'):
    fields = ['rights','main_fills','main_held','main_orders','main_G','main_C','main_P']
    x = load(n,fields=fields)
    dates = a.read_dates()
    prior=load(190,fields=fields)['D']
    for k,item in prior.items():
        np.testing.assert_array_equal(x['D'][k],item)
    ref = x['H']
    rows = []
    for key in 'ABCDEF':
        b = x[key]
        episodes = trace(b['rights'],ref['rights'],b['main_orders'],b['main_fills'],b['main_held'])
        offset = len(b['rights'])//9-len(dates)
        for h in ('h1','h2'):
            mask = a.rubrics(dates)[h]
            group = [(i-offset,j,v) for i,j,v in episodes if mask[i-offset]]
            close = [(i,j) for i,j,v in group if v=='sale']
            missing = (ref['main_fills']>0)&(b['main_fills']<=0)
            rows.append([key,h,len(group),len(close),len(set(dates[i].astype('datetime64[M]') for i,j in close)),
                len(set(j for i,j in close)),sum(v=='back' for i,j,v in group),
                sum(v=='edge' for i,j,v in group),missing[-9*len(mask):][mask.repeat(9)].sum()])
    print(table(['Книга','Часть','Начато','Продано','Месяцы','Имён','Снова H','На краю',
                 'Нет той же покупки H'],rows))
    print()
    rows = []
    for k,letters in zip('ABC',refs.split(',')):
        b = x[k]
        for j in letters:
            c = x[j]
            for h in ('h1','h2'):
                m = a.rubrics(dates)[h]
                def data(y,kind):
                    return y['main_'+kind][-len(m):][m]
                changes = {v:data(b,v)-data(c,v) for v in 'PGC'}
                diff = np.logical_or.reduce([np.abs(v)>1e-12 for v in changes.values()])
                net = 100*(changes['G']-changes['C']).sum()/17
                rows.append([k,j,h,len(set(dates[m][diff.any(1)].astype('datetime64[M]'))),
                             diff.any(0).sum(),round(net,4)])
    print(table(['Идея','Контроль','Часть','Месяцев','Имён','Разность'],rows))


if __name__=='__main__':
    show(int(sys.argv[1]),*sys.argv[2:])
