"""Financial dates, slot-level co-losses, exact order intersections, and movable costs."""
from decimal import Decimal as D
from itertools import combinations
from math import comb
from audit06.aggregate import group
from audit07.panels import DAYS,BOOKS,PARTS,CENTRES,fmt,panel,render,selected,total,close
from narrative07.masks import YEARS,PAIRS
from risk07.units import WARNING

EV='E_REF'
KEYS=[EV,*CENTRES,'AJ','BY','Q','AR','BR','CR','A2','B2','C2']
BASES=('calendar','active','overlap')


def pp(*values):
    return [fmt(D(x)*100,5) for x in values]


def header(title):
    return ['# С5‑07. '+title,'','[Отчёт](REPORT.md) · [Сверка](VERIFY.md) · '
            '[Метод](../risk07/METHOD.md)','',WARNING,'']


def co_loss(names,rows,levels):
    """For m losing stocks the pairs count m choose 2. Each loss is included m-1 times."""
    assert len(names)==17 and len(rows)==136
    assert {tuple(sorted((v['left'],v['right']))) for v in rows}==set(combinations(sorted(names),2))
    hits=0
    shared=D(0)
    for r in levels:
        m=int(r['label'])
        assert 0<=m<=17 and r['observations']==17*r['dates']
        hits+=comb(m,2)*r['dates']
        shared+=max(0,m-1)*r['loss']
    assert all(r['dates']>=0 and r['pair_loss']<=0 for r in rows)
    assert hits==total(rows,'dates')
    close(shared,total(rows,'pair_loss'))
    if hits:
        a=min(rows,key=lambda x:(x['pair_loss'],x['left'],x['right']))
        return [hits,a['left']+'+'+a['right'],a['dates'],*pp(a['pair_loss'])]
    return [0,'—',0,'—']


def risk(t):
    out=header('Совместные потери и просадка')
    out+=['Синхронный день содержит убытки трёх и более бумаг. Вклад дня в п.п. включает '
          'все бумаги. Просадка EW построена по сумме дневных проводок портфеля. В критериях '
          'используется средняя просадка отдельных бумаг. Справа сумма числа пар с общим '
          'убытком по дням и одна пара с наибольшим суммарным убытком на таких датах. '
          'При отсутствии совместного убытка пара не выбирается. Складывать вклады пар '
          'для оценки потерь портфеля нельзя.']
    s=group(t['slices'],'book group label')
    grid=group(t['dd'],'book t')
    names={q['ticker'] for q in t['units']}
    rows=[]
    for k in BOOKS:
        loss=selected(t['slices'],book=k,group='losses')
        many=[q for q in loss if int(q['label'])>=3]
        syn=selected(t['slices'],book=k,group='sync',label='1')
        close(total(many,'net'),total(syn,'net'))
        assert total(many,'dates')==total(syn,'dates')
        assert total(loss,'dates')==s[k,'total','R']['dates']
        q=grid[k,'EW']
        close(q['sync']+q['other'],q['dd'])
        rows.append([k,total(many,'dates'),*pp(total(many,'net'),q['dd'],q['sync'],q['other']),
                    *co_loss(names,selected(t['loss_pairs'],book=k),loss)])
    panel(out,'Книга Дат Вклад EW Синхр. Прочие Пар·дней Пара Дат Убыток',rows)
    out+=['## Когда обе книги теряют деньги','',
          'calendar включает все финансовые даты, active требует активности обеих книг в течение '
          'даты, overlap фактического пересечения времени владения. Показаны число отобранных '
          'дат, корреляция результатов и число дат, на которых обе суммы отрицательны. '
          'Вклад каждой книги в п.п. включает её проводки за весь такой день. Время в паре '
          'может совпасть по разным бумагам. Пустая корреляция не означает нулевую зависимость.']
    matrix=group(selected(t['risk'],section='base'),'a b part basis')
    assert len(matrix)==comb(26,2)*9
    rows=[]
    for a,b in combinations(BOOKS,2):
        for basis in BASES:
            v=matrix[a,b,'R',basis]
            for f in ('n','joint_losses','loss_a','loss_b'):
                close(v[f],sum(matrix[a,b,p,basis][f] for p in PARTS))
            for p in (*PARTS,'R'):
                r=matrix[a,b,p,basis]
                assert 0<=r['joint_losses']<=r['n']
                if (a,b) in comparisons():
                    rows.append([a,b,p,basis,r['n'],fmt(r['corr']),r['joint_losses'],
                                 *pp(r['loss_a'],r['loss_b'])])
    panel(out,'Книга₁ Книга₂ Часть Сетка Дат Корр. Обе<0 Вклад₁ Вклад₂',rows)
    return render(out)


def comparisons():
    original=[(EV,k) for k in CENTRES]+[(k,'E_'+k) for k in 'ABC']
    original+=[*combinations('ABC',2),*combinations(CENTRES[3:],2),*PAIRS.items()]
    original+=[('E_'+a,'E_'+b) for a,b in PAIRS.items()]
    original+=[(k,k+'R') for k in 'ABC']
    return {tuple(sorted(pair,key=BOOKS.index)) for pair in original}


def numbers(seq):
    return [sum(x>0 for x in seq),sum(x==0 for x in seq),sum(x<0 for x in seq)]


def extremes(net,by):
    values={k:net-v for k,v in by.items()}
    lo=min(values,key=lambda k:(values[k],k))
    hi=max(values,key=lambda k:(values[k],k))
    return ['/'.join(map(str,numbers(values.values()))),lo,*pp(values[lo]),hi,*pp(values[hi])]


def names(t):
    out=header('Источники результата по бумагам')
    out+=['Все суммы по финансовым датам в п.п. портфеля. По совмещённым книгам показана '
          'разность с E_REF. Для остальных столбцов показаны собственные значения. '
          'Н считает покупки по дню начисления. ΔП — изменение платы за загрузку при '
          'совмещении относительно суммы раздельных книг. Нулевые по смыслу разности '
          'могут содержать след округления.']
    grid=group(t['ticker_year'],'book year t')
    stocks=sorted({v['ticker'] for v in t['units']})
    assert len(grid)==len(BOOKS)*len(YEARS)*len(stocks)
    s=group(t['slices'],'book group label')
    rows=[]
    for stock in stocks:
        for idea in 'ABC':
            ref=PAIRS[idea]
            def size(k,f):
                v=sum(grid[k,y,stock][f] for y in YEARS)
                close(v,s[k,'t',stock][f])
                return v
            m='E_'+idea
            def change(f):
                return size(m,f)-size(EV,f)
            extra=change('rf')-size(idea,'rf')
            close(change('net')-change('xs')-size(idea,'rf'),extra)
            rows.append([stock,idea,size(idea,'buy'),*pp(size(idea,'net')+size(idea,'fee'),
                         size(idea,'fee'),size(idea,'net'),size(idea,'xs')),ref,
                         *pp(size(ref,'net'),size(idea+'R','net'),size(EV,'net'),
                             change('net'),change('xs'),extra)])
    panel(out,'Имя День Н Вал К net X База net_базы net_окна net_вечера Δnet ΔX ΔП',rows)
    out+=['## Совместное исключение года и имени','',
          'Вклад в net вычитается при неизменных покупках и делителе 17. Отдельно удалён '
          'один год, одна бумага и оба сразу. Плюс/ноль/минус относится к знакам остатков. '
          'Показаны ключи и величины худшего и лучшего остатка. Сравнения не являются '
          'новыми независимыми опытами. Здесь не пересобираются ни касса, ни условные ячейки.']
    rows=[]
    pairs=[(k,None) for k in KEYS]+list(PAIRS.items())+[(k,k+'R') for k in 'ABC']
    pairs+=[('E_'+k,EV) for k in 'ABC']
    for a,b in pairs:
        for part,years in [('R1',YEARS[:4]),('R2',YEARS[4:]),('R',YEARS)]:
            v={(y,k):grid[a,y,k]['net']-(grid[b,y,k]['net'] if b else 0)
               for y in years for k in stocks}
            full=sum(v.values())
            level='total' if part=='R' else 'part'
            close(full,s[a,level,part]['net']-(s[b,level,part]['net'] if b else 0))
            yy={y:sum(v[y,k] for k in stocks) for y in years}
            kk={k:sum(v[y,k] for y in years) for k in stocks}
            both={y+'+'+k:yy[y]+kk[k]-value for (y,k),value in v.items()}
            close(sum(both.values()),full*(len(stocks)+len(years)-1))
            for mode,data in [('год',yy),('имя',kk),('оба',both)]:
                rows.append([a,b or '—',part,*pp(full),mode,*extremes(full,data)])
    panel(out,'Книга База Часть net Ось +/0/− Ключ_min Мин Ключ_max Макс',rows)
    return render(out)


def shared(t):
    out=header('Вечер, день и повторяющиеся покупки')
    out+=['В каждой части и на всём R показаны суммы на датах совместного убытка, '
          'на участках от вершины до дна у трёх портфелей и на всей сетке. '
          'День и вечер в п.п., как и разность платы объединённой книги и суммы '
          'двух отдельных. Число совместных убытков относится к выбранному участку. '
          'Сравнение основано на проводках за финансовую дату, владение в одно время '
          'проверяется отдельно в [RISK](RISK.md).']
    clock=group(t['clock'],'book part')
    dd=group(t['dd'],'book t')
    m=group(selected(t['risk'],section='sleeve'),'book part scope')
    grid=group(selected(t['risk'],section='base'),'a b part basis')
    totals=[]
    details=[]
    for k in DAYS:
        seq=('E_'+k,k,EV)
        for part in (*PARTS,'R'):
            periods=PARTS if part=='R' else (part,)
            def gap(field):
                x,y,z=[sum(clock[j,r][field] for r in periods) for j in seq]
                return x-y-z
            for scope in ('entire','joint_loss','dd_joint','dd_day','dd_night'):
                v=m[k,part,scope]
                assert v['n']>=v['joint_days']>=0
                close(v['joint'],v['day']+v['night'])
                if scope=='joint_loss':
                    pair=grid[EV,k,part,'calendar']
                    assert v['n']==v['joint_days']==pair['joint_losses']
                    close(v['day'],pair['loss_b'])
                    close(v['night'],pair['loss_a'])
                if scope=='entire':
                    for f in ('entry_out','financial_out'):
                        close(v[f],gap(f))
                    close(gap('funding'),v['rf_gap'])
                    close(gap('net'),0)
                    close(gap('x'),gap('net')-v['rf_gap'])
                    close(gap('k'),gap('entry_net')-gap('entry_out'))
                    close(gap('reduced'),gap('net')-gap('financial_out'))
                    totals.append([k,part,gap('n'),*pp(*map(gap,('net','funding','x','entry_out',
                                   'k','financial_out','reduced')))])
                if part=='R' and scope.startswith('dd_'):
                    key=scope[3:]
                    i=('joint','day','night').index(key)
                    close(v[key],dd[seq[i],'EW']['dd'])
                details.append([k,part,scope,int(v['n']),int(v['joint_days']),
                                *pp(*[v[f] for f in ('joint','day','night','rf_gap')])])
    panel(out,'День Часть Даты n Оба<0 Вместе День Вечер ΔП',details)
    out+=['## Расхождения после объединения','',
          'Везде объединённая книга минус сумма двух отдельных. Снятие лучших 5% по дате '
          'покупки даёт K, по дате начисления даёт reduced. Плата за загрузку пересчитана '
          'на общем пути. Денежные изменения в п.п.']
    panel(out,'День Часть Δn Δnet ΔП ΔX Δснято_вход ΔK Δснято_дата Δreduced',totals)
    out+=['## Пересечения по бумаге, дате решения и виду','',
          'Общие покупки выбраны по совместным ключам. Уб. — число общих позиций, убыточных '
          'у всех. Денежные суммы в п.п. по каждой книге. Последние две колонки для DAY '
          'содержат число совместно убыточных финансовых дней и вклад книги на них. '
          'Они включают все её сделки, в том числе разные бумаги и вечерние позиции.']
    records=[]
    for v in t['intersections']:
        f=v['joint_loss']
        records.append([v['group'],v['part'],v['kind'],v['book'],v['n'],v['dates'],v['tickers'],
                        v['negative'],*pp(v['net']),int(v['joint_loss_dates']) if f is not None else '—',
                        fmt(f*100,5) if f is not None else '—'])
    panel(out,'Группа Часть Вид Книга n Дат Имен Уб. net Дней Вклад',records)
    return render(out)


def ranks(t):
    out=header('Исполнение и чувствительность к лучшим сделкам')
    out+=['Полное исполнение. За весь R в п.п. и долях оборота от номинала портфеля. '
          'В каждой строке проверены поимённые изменения между совмещённой и отдельной '
          'книгами. Показаны права, подачи, входы, продажи, оборот и net вечерней части. '
          'Последние шесть столбцов содержат разность по каждому из этих показателей '
          'для любой из двенадцати совмещённых книг к E_REF. Для денег и оборота '
          'нулём отмечено совпадение в пределах 2·10⁻¹² доли.']
    cols='rights submitted buys sales turn net'.split()
    sleeves=group(selected(t['composition'],section='sleeve'),'book kind ticker')
    rows=[]
    for name in sorted(v['ticker'] for v in t['units']):
        for k in DAYS:
            for kind in ('DAY','NIGHT'):
                v=sleeves[k,kind,name]
                for f in cols:
                    close(v[f],v['solo_'+f])
        first=sleeves['A','NIGHT',name]
        for k in DAYS:
            for f in cols:
                close(first[f],sleeves[k,'NIGHT',name][f])
        rows.append([name,*[int(first[f]) for f in cols[:4]],fmt(first['turn'],6),
                    *pp(first['net']),*([0]*6)])
    panel(out,'Имя Права Подано Вход Продано Оборот net Δправ Δподано Δвход Δпродано Δоборота Δnet',rows)
    out+=['## Изменение состава','',
          'Ключ включает бумагу, дату решения и вид. Для каждой основной пары указаны '
          'общие и сдвинутые покупки, новые и потерянные. net относится к части покупки, '
          'денежные разности в п.п. Сдвиг снятия по общим сделкам показан отдельно '
          'от вклада снятия по непарным. Разн. — число отличающихся отметок снятия '
          'на сделках, купленных обеими сторонами.']
    diff=group(t['differences'],'a b part')
    rows=[]
    for k,controls in dict(A=('AJ','Q','AR','A2'),B=('BY','Q','BR','B2'),C=('Q','CR','C2')).items():
        for prefix in ('','E_'):
            a=prefix+k
            for b in [prefix+u for u in controls]+([EV] if prefix else []):
                for part in PARTS:
                    shifts=selected(t['moves'],a=a,b=b,part=part)
                    v=diff[a,b,part]
                    groups=[selected(shifts,state=s) for s in ('COMMON','MOVED','ADDED','LOST')]
                    assert sum(map(len,groups))==len(shifts)
                    u,w=total(shifts,'out_unique_5'),total(shifts,'out_common_5')
                    close(v['entry_net'],total(shifts,'net'))
                    close(v['k'],v['entry_net']-u-w)
                    rows.append([a,b,part,*map(total,groups),total(shifts,'different_5'),
                        *pp(total(groups[2],'net'),total(groups[3],'net'),v['entry_net'],u,w,v['k'],
                            v['clean'],v['reduced'])])
    panel(out,'Книга База Часть Общ. Сдв. Нов. Пот. Разн. Нов. Пот. Δnet Непар. Общ. ΔK Δчист. Δred.',rows)
    out+=['## Снятие по всему R','',
          'Для каждой доли лучшие позиции выбраны один раз по всему интервалу. Рядом приведены '
          'число снятий, сумма снятия и остаток, затем их разности к двум книгам с раздельным '
          'ранжированием. День и вечер повторяются в составе расчёта соответствующего E_.']
    tail=group(t['tail'],'book top')
    rows=[]
    for k in DAYS:
        for i in (1,5,10):
            x,y,z=[tail[j,i] for j in ('E_'+k,k,EV)]
            close(x['removed']+x['left'],y['removed']+y['left']+z['removed']+z['left'])
            rows.append([k,i,x['n'],y['n']+z['n'],*pp(x['removed'],x['left'],y['left'],z['left'],
                        x['removed']-y['removed']-z['removed'],x['left']-y['left']-z['left'])])
    panel(out,'День % Вместе Отдельно Снято Остаток День Вечер Δснятия Δостатка',rows)
    return render(out)
