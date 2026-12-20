"""Co-movement of historical relative gains and breadth across the 14 robustness cases."""
import pandas as pd
import numpy as np
from episodes189 import load,net,chain,HERE,halves,dates,by_month,section,a,fields


def show():
    df=pd.read_csv(HERE/'CANDIDATES.csv',index_col=0)
    third=df.loc[df.series==3]
    picks=chain(third)[1].sort_values('negative')
    assert len(picks)==14
    vectors=[]
    rows=[]
    for label in picks.index:
        b=load(int(label[:-1]),fields=fields)
        item=b[label[-1]]
        controls=[b['K0'],b['H']]
        changes=[net(item)-net(base) for base in controls]
        vectors.append(np.stack(changes,axis=0))
        def rate(x,m):
            amount=net(x)[m].sum()
            norm=x['main_P'][-len(dates):][m].sum()/17
            return amount/norm,norm
        def equal(m):
            l,u=rate(item,m)
            r,v=rate(b['H'],m)
            return (l-r)*min(u,v)
        lost=changes[1]
        rows.append([label,*[lost[m].sum() for m in halves],*[equal(m) for m in halves],
            *[by_month(item,b['H'],m)[0] for m in halves]])
    section('Отличие от H среди четырнадцати',
            ['Идея','Деньги I','Деньги II','Равно I','Равно II','Месяцы I','Месяцы II'],rows)
    rows=[]
    v=np.stack(vectors)
    for i,control in enumerate(('К0','H')):
        for h,scope in enumerate(halves,1):
            segment=v[:,i][:,scope]
            calendar=dates[scope].astype('datetime64[M]')
            for label,groups,income in (
                ('Месяц',sorted(set(calendar)),np.stack([segment[:,calendar==d].sum((1,2))
                   for d in sorted(set(calendar))],axis=1)),
                ('Бумага',a.TICKERS,segment.sum(1))):
                median=np.median(income,axis=0)
                for k in (median.argmin(),median.argmax()):
                    residual=income.sum(1)-income[:,k]
                    rows.append([control,h,label,str(groups[k]),(income[:,k]>1e-10).sum(),
                        income[:,k].min(),median[k],income[:,k].max(),
                        (income.sum(1)>1e-10).sum(),(residual>1e-10).sum()])
    section('Синхронность результата по крайним медианам в группе',
            ['Пара','Часть','Срез','Значение','Плюс в срезе','Минимум','Медиана','Максимум',
             'Плюс частей','После удаления'],rows)
    for label in ('161A','161C'):
        b=load(161,fields=fields)
        for k in ('D','E'):
            print(label,k,*[round(float((net(b[label[-1]])-net(b[k]))[m].sum()),4) for m in halves])


if __name__=='__main__':
    show()
