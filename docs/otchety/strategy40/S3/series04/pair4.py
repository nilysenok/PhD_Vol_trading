"""Per-half contrast coverage and net effect by alternative."""
from read4 import load,np,table,a,sys


def show(n,refs='D,E,F'):
    fields = ['rights','main_fills','main_held','main_orders','main_G','main_C','main_P']
    x = load(n,fields=fields)
    dates = a.read_dates()
    rows=[]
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
