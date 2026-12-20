"""Repeats inside one uninterrupted H entitlement, separated from later readmissions."""
from read4 import load,np,table,a,sys


def show(n):
    x=load(n,fields=['rights','main_fills','main_held'])
    dates=a.read_dates()
    off=len(x['H']['rights'])-9*len(dates)
    rows=[]
    for k in ('H',*'ABCDEF'):
        deals=[]
        for j in range(17):
            active=x['H']['rights'][:,j]
            t=np.flatnonzero(x[k]['main_fills'][:,j])
            for i in range(2,len(t),2):
                start,exit_,buy=t[i-2:i+1]
                if not active[start:buy+1].all():
                    continue
                count=1
                while i-2-2*count>=0 and active[t[i-2-2*count]:start].all():
                    count+=1
                deals.append(((buy-off)//9,j,i+1<len(t),buy//9==exit_//9,count))
        for h in ('h1','h2'):
            m=a.rubrics(dates)[h]
            group=[q for q in deals if m[q[0]]]
            rows.append([k,h,len(group),sum(q[2] for q in group),sum(q[3] for q in group),
                sum(q[4]>1 for q in group),len(set(dates[q[0]].astype('datetime64[M]') for q in group)),
                len(set(q[1] for q in group))])
    print(table(['Книга','Часть','Повторы в праве','Завершены','Сразу в тот же день',
                 'После двух и более','Месяцы входа','Имён'],rows))


if __name__=='__main__':
    show(int(sys.argv[1]))
