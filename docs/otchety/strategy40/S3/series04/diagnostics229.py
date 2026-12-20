"""Audit relative calendar and actual trading changes on signed outputs only."""
import io
import sys
import contextlib
import numpy as np
import pandas as pd
from read4 import load,a,HERE
from history229 import chain
from episodes189 import halves,dates,fields,net,by_month,section,money,values


def aligned(b,h,m):
    def item(x):
        cap = x['main_P'][-len(dates):][m].sum()/17
        return net(x)[m].sum()/cap,cap
    l,u = item(b)
    r,v = item(h)
    return (l-r)*min(u,v)


def report():
    df = pd.read_csv(HERE/'CANDIDATES.csv',index_col=0)
    current = df[(df.series==4)&df.current]
    selected = chain(current)[1].sort_values('negative')
    assert len(selected)==18
    groups = {}
    contrasts,calendar,exits,layers,other = [],[],[],[],[]
    marks = ['2016-10','2021-09']
    time = dates.astype('datetime64[M]')
    print('# S3 · подписанные книги 190–229\n')
    print('Дополнительное описание 18 вариантов после проверок [обзора](REVIEW.md) '
          'кроме повторной выборки. Части I и II по 2015–18 и 2019–21. Деньги после '
          'комиссии в пунктах номинала. Все месяцы относятся к развитию стратегии.\n')
    for name,row in selected.iterrows():
        n = int(name[:-1])
        if n not in groups:
            groups[n] = load(n,fields=fields)
        data = groups[n]
        b,h = data[name[-1]],data['H']
        contrast=net(b)-net(h)
        attrs = net(b)-net(data['K0'])
        contrasts.append([name,row.early,row.late,row.equal_k1_early,row.equal_k1_late,
            row.stress0,row.stress1,row.omit_year,row.omit_stock,row.negative,row.q5])
        months=[by_month(b,h,m) for m in halves]
        exits.append([name,*[contrast[m].sum() for m in halves],
            *[aligned(b,h,m) for m in halves],*(x[0] for x in months),*money(b,h)])
        for label,ref in [('К0',data['K0']),('H',h)]:
            for i,mask in enumerate(halves,1):
                calendar.append([name,label,i,*by_month(b,ref,mask)])
        layers.append([name,row.expo,row.fee,row.idle,row.trimmed,row.losses,row.joint,
                       *[(b[k]-h[k]).sum()*100 for k in ('night','intra','payout','fee')]])
        other.append([name,*[attrs[m&(time!=np.datetime64(month))].sum()
                              for m,month in zip(halves,marks)],
                      *[contrast[m&(time!=np.datetime64(month))].sum()
                        for m,month in zip(halves,marks)],
                      *[attrs[m].sum()-attrs[m].sum(0).max() for m in halves]])
    section('Отбор до применения обязательной повторной выборки',
            ['Имя','К0 I','К0 II','К1 равно I','К1 равно II','Стресс К0','Стресс К1',
             'Без года','Без бумаги','Минимум ≤0','Элемент 5'],contrasts)
    print('Стресс показывает худший результат из десяти на пару, пять режимов в двух частях. '
          'Изъятие одного года или одной бумаги к К0 относится ко всему периоду.\n')
    section('К H на собственном и меньшем капитале, покрытие и изменение исполнений',
            ['Имя','I','II','Равно I','Равно II','Месяцы I','Месяцы II','Замены',
             'Раньше, шт.','Разность','Тогда же, шт.','Разность','Позже, шт.','Разность'],exits)
    print('Замены за всё время по входам за вычетом отсутствующих. Общие покупки по имени '
          'и часу, включая край и возможную смену доли. H воспроизводит 148C.\n')
    section('Риск и источники отличия от H',
            ['Имя','Загрузка, %','Плата','Простой','Без 5%','Сумма потерь','Общие с S4, дней',
             'Перенос','Внутри дня','Выплаты','Плата к H'],layers)
    print('Последние четыре колонки к H. Положительная разница комиссии уменьшает результат.\n')
    section('Без октября 2016 в I и сентября 2021 во II',
            ['Имя','К0 I','К0 II','H I','H II','К0 без лучшей бумаги I','К0 без лучшей бумаги II'],other)
    print('Изъятие бумаги отдельно от изъятия месяца, в каждой части по её наибольшему вкладу.\n')
    section('Устойчивость по календарю',
            ['Имя','Пара','Часть','Различий','Плюсовых','Медиана','Лучший','Без него','Пар ≤0'],calendar)
    print('Различия по месяцам, положительные с допуском 10⁻¹⁰. Остатки при удалении пары месяцев '
          'из 1 128 пар в I или 630 во II.\n')
    overlap(groups)


def overlap(groups):
    data = [('197A',groups[197]['A']),('197C',groups[197]['C']),
            ('228C',groups[228]['C']),('229B',groups[229]['B'])]
    h = groups[197]['H']
    controls = values(h)
    changes,summary = {},[]
    for name,b in data:
        pairs = values(b)
        common = set(controls)&set(pairs)
        selected = {k:pairs[k][1]-controls[k][1] for k in common if pairs[k][0]>controls[k][0]}
        changes[name] = selected
        desc = sorted(selected.items(),key=lambda z:z[1],reverse=True)
        for k,v in desc[:3]:
            j,t = k
            summary.append([name,a.TICKERS[j],str(dates[t//9-144]),int(t%9+10),
                (controls[k][0]//9-t//9),(pairs[k][0]//9-t//9),v])
    section('Три наибольшие прибавки при более поздней продаже общей с H покупки',
            ['Имя','Бумага','Покупка','Час','Срок H','Срок книги','Разность'],summary)
    print('Сроки в разности номеров сессий. Классификация по итогам, без использования в правиле.\n')
    rows = []
    for i,(l,left) in enumerate(changes.items()):
        for r,right in list(changes.items())[i+1:]:
            shared = sorted(set(left)&set(right))
            rows.append([l,r,len(left),len(right),len(shared),sum(left[k] for k in shared),
                         sum(right[k] for k in shared),sum(left[k] for k in left.keys()-set(shared)),
                         sum(right[k] for k in right.keys()-set(shared))])
    section('Общие случаи продления относительно H',
            ['Первая','Вторая','Всего I','Всего II','Совпало','Попарно I','Попарно II',
             'Прочие I','Прочие II'],rows)
    print('В этой таблице I и II обозначают сравниваемые книги за весь период. '
          'Совпадение по входу с более поздней продажей, срок может различаться.')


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
