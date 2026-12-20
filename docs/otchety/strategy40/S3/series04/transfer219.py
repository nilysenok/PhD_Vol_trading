"""Audit one replacement at each H publication, regardless of expiry or sale."""
from read4 import load,np,a,table,sys


def inspect(n):
    x=load(n,fields=['main_reasons','ranking','main_fills','main_held','rights'])
    dates=a.read_dates()
    off=len(x['H']['rights'])//9-len(dates)
    events=np.r_[np.flatnonzero(x['H']['ranking'])+off,len(x['H']['rights'])//9]
    rows=[]
    for k in 'ABCEF':
        b=x[k]
        seen=b['main_reasons']
        fills=b['main_fills']
        counts=np.zeros((len(dates),9),int)
        for t,z in zip(events[:-1],events[1:]):
            if not (seen[t]==1).any():
                continue
            j,=np.flatnonzero(seen[t]==1)
            q,=np.flatnonzero(seen[t]==2)
            assert b['main_held'][9*t-1,j] and not b['main_held'][9*t-1,q]
            sale=np.flatnonzero(fills[9*t:9*z,j]<0)+9*t
            selected=np.argwhere(np.isin(seen[t:z],(3,5)))
            row=counts[t-off]
            row[:3]=[1,bool(len(sale)),len(selected)]
            if not len(selected):
                row[3]=z!=events[-1]
                row[4]=z==events[-1]
                continue
            (delay,paper),=selected
            start=9*(t+delay)
            assert delay>0 and (k=='E' or (len(sale) and sale[0]<start))
            buys=np.flatnonzero(fills[start:9*z,paper]>0)+start
            if len(buys) and k!='E':
                assert buys[0]>sale[0]
            row[5:]=[delay,paper!=q,len(buys),sum((fills[r+1:,paper]<0).any() for r in buys)]
        for h in ('h1','h2'):
            rows.append([k,h,*counts[a.rubrics(dates)[h]].sum(0)])
    print(table(['Книга','Часть начала','Пар','Продан','Выдано','Сброс или отказ',
                 'Край без решения','Дней до выдач','Иное имя','Покупки','Завершены'],rows))


if __name__=='__main__':
    inspect(int(sys.argv[1]))
