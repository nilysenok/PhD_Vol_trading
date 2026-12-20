"""Compare signed main books by calendar, common entries, realized tenure and tail risk."""
import sys
import io
import contextlib
import numpy as np
import pandas as pd
from read3 import load,table,a,HERE
from history189 import chain

dates = a.read_dates()
halves = [a.rubrics(dates)[x] for x in ('h1','h2')]
fields = ['main_P','main_G','main_C','main_fills','main_held','trades','rights','fee','payout','night','intra']


def net(x):
    return (x['main_G']-x['main_C'])[-1765:]*100/17


def values(x):
    return {(int(j),int(t)):(int(u),v,int(edge)) for j,t,u,v,edge in x['trades']}


def money(x,y):
    left,right=values(x),values(y)
    common=left.keys()&right.keys()
    replacement=sum(left[k][1] for k in left.keys()-common)-sum(right[k][1] for k in right.keys()-common)
    cells=[]
    for group in (-1,0,1):
        diff=[left[k][1]-right[k][1] for k in common if np.sign(left[k][0]-right[k][0])==group]
        cells.append((len(diff),sum(diff)))
    assert abs(sum(z for _,z in cells)+replacement-(net(x)-net(y)).sum())<1e-8
    return [replacement,*[z for row in cells for z in row]]


def by_month(b,ref,mask):
    diff=net(b)-net(ref)
    used=(np.abs(diff)>1.e-10)
    for k in ('main_P','main_C'):
        used |= np.abs((b[k]-ref[k])[-1765:])>1.e-12
    months,inv=np.unique(dates[mask].astype('datetime64[M]'),return_inverse=True)
    total=np.bincount(inv,weights=diff[mask].sum(1))
    top=total.argmax()
    pair=total.sum()-total[:,None]-total[None,:]
    return (len(np.unique(inv[used[mask].any(1)])),(total>1.e-10).sum(),
            np.median(total),str(months[top]),total.sum()-total[top],int(np.triu(pair<=0,1).sum()))


def present(v):
    if isinstance(v,(np.floating,float)):
        return round(float(v),3)
    return v


def section(label,cols,data):
    print('## '+label+'\n')
    print(table(cols,[[present(v) for v in row] for row in data]))
    print()


def report():
    df=pd.read_csv(HERE/'CANDIDATES.csv',index_col=0)
    df=df[df.current&(df.series==3)]
    shortlist=chain(df)[1].sort_values('negative')
    assert len(shortlist)==14
    labels=shortlist.index.tolist()+['165C','185C','187C']
    groups={}
    for name in labels:
        n=int(name[:-1])
        if n not in groups:
            groups[n]=load(n,fields=fields)
    rows,calendar,exits,layers=[],[],[],[]
    for name in labels:
        row=df.loc[name]
        data=groups[int(name[:-1])]
        b=data[name[-1]]
        h=data['H']
        contrast=net(b)-net(h)
        rows.append([name,row.early,row.late,row.equal_k1_early,row.equal_k1_late,row.stress0,row.stress1,
                     row.omit_year,row.omit_stock,row.negative,row.q5])
        months=[by_month(b,h,m) for m in halves]
        exits.append([name,*[contrast[m].sum() for m in halves],*(x[0] for x in months),*money(b,h)])
        for label,ref in [('К0',data['K0']),('H',h)]:
            for i,mask in enumerate(halves,1):
                calendar.append([name,label,i,*by_month(b,ref,mask)])
        layers.append([name,row.expo,row.fee,row.idle,row.trimmed,row.losses,row.joint,
                       *[(b[k]-h[k]).sum()*100 for k in ('night','intra','payout','fee')]])
    print('# S3 · дополнительные срезы по итогам 189\n')
    print('Суммы после платы в пунктах номинала. Части по календарю 2015–18 и 2019–21. '
          'Первыми стоят 14 вариантов из дополнительной проверки [обзора](REVIEW.md). '
          '165C вынесен для сравнения с формальным составом отказов. 185C и 187C показывают ограничение третьего места. '
          'Срезы описательные. Ни одно новое правило на рынке не рассчитывалось.\n')
    section('Сравнения на исходном капитале и при равной загрузке',
            ['Имя','К0 I','К0 II','К1 равно I','К1 равно II','Стресс К0','Стресс К1',
             'Без года','Без бумаги','Минимум ≤0','Элемент 5'],rows)
    print('Стресс — наименьшая разность по обеим частям для пяти сценариев задержки и платы. '
          'Исключения даны для К0 по полному периоду. Элемент 5 по 10 000 перевыборок относится к затронутому месяцу.\n')
    section('Смена времени выхода при том же фактическом входе',
            ['Имя','H I','H II','Месяцы I','Месяцы II','Замены','Раньше, шт.','Разность',
             'Тогда же, шт.','Разность','Позже, шт.','Разность'],exits)
    print('H — 148C. Первые две разности по дням, далее за весь период. Замены — вклад отсутствующих в H '
          'входов за вычетом пропущенных. Остальные три группы сопоставлены по бумаге и открытию, '
          'включают остаток на краю. При одинаковых выходах возможны разные доли.\n')
    section('Расходы и источники отличия от H',
            ['Имя','Загрузка, %','Плата','Простой','Без 5%','Сумма потерь','Общие с S4, дней',
             'Перенос','Внутри дня','Выплаты','Плата к H'],layers)
    print('Последние четыре столбца — разности к H. Положительная разница платы уменьшает итог.\n')
    duration=[]
    for name in ['161C','165B','174B','158C','185C','187C']:
        data=groups[int(name[:-1])]
        b=data[name[-1]]
        for k in ('K0','H'):
            ref=data[k]
            left,right=values(b),values(ref)
            common=left.keys()&right.keys()
            for length,lo,hi in [('0–1',0,1),('2–5',2,5),('6–20',6,20),('>20',21,2000)]:
                group=[key for key,v in right.items() if not v[2] and lo<=v[0]//9-key[1]//9<=hi]
                overlap=common.intersection(group)
                control=sum(right[q][1] for q in group)
                missed=sum(right[q][1] for q in set(group)-common)
                gain=sum(left[q][1]-right[q][1] for q in overlap)
                duration.append([name,k,length,len(group),control,len(overlap),missed,gain])
    section('Длительность завершённых сделок контроля',
            ['Имя','Пара','Срок','Входы','Итог пары','Общие','Пропущенные','Разность общих'],duration)
    print('Срок — разность номеров сессий выхода и покупки контроля. '
          'Пропущенные показаны со знаком их вклада в контроль. Новые входы испытуемой книги сюда не входят. '
          'Эта длительность ещё неизвестна при покупке.\n')
    section('Зависимость от лучших месяцев',
            ['Имя','Пара','Часть','Разных','Плюсовых','Медиана','Лучший','Без него','Пар ≤0'],calendar)
    print('Медиана по всем месяцам части. Для числа плюсовых месяцев применён допуск 10⁻¹⁰ п.п. '
          'Последний столбец показывает число неположительных остатков после изъятия двух месяцев '
          'из 1 128 пар в первой части и 630 во второй.')


if __name__=='__main__':
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf):
        report()
    content=buf.getvalue()
    path=HERE/'DIAGNOSTICS.md'
    if '--write' in sys.argv and not path.exists():
        with path.open('x') as out:
            out.write(content)
    if path.exists():
        assert path.read_text()==content
    print(content,end='')
