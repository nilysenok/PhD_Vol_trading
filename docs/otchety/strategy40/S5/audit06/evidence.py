"""Recount signs and decompose the published paired changes. No input access."""
from decimal import Decimal as D
from fractions import Fraction
from itertools import product
from audit06.aggregate import MAIN, group, count
from audit06.paths import UNIT, total, audit_masks
from audit06.tables import fmt, panel, selected, document, PARTS, YEARS, CENTRES, DAY

PAIRS = [*MAIN.items(), *(('E_'+k,'E_REF') for k in MAIN)]
U = 10**12


def masks(annual, dates, n):
    """Use one common sign per block for all three comparisons."""
    assert n in (16,128) and len(dates)==7 and min(dates)>0
    assert set(annual)==set(MAIN) and all(len(row)==7 for row in annual.values())
    groups=(0,0,1,1,2,2,3) if n==16 else tuple(range(7))
    def score(line,signs):
        v=[x*signs[i] for i,x in zip(groups,line)]
        return min(Fraction(sum(v[:4]),sum(dates[:4])),Fraction(sum(v[4:]),sum(dates[4:])))
    perm=[{k:score(row,signs) for k,row in annual.items()}
          for signs in product([1,-1],repeat=1+max(groups))]
    assert len(perm)==n
    result={}
    for k,target in perm[0].items():
        raw=sum(q[k]>=target for q in perm)
        joint=sum(max(q.values())>=target for q in perm)
        result[k]=[target,raw,joint]
    prev=0
    for i,k in enumerate(sorted(result,key=lambda j:result[j][1])):
        prev=min(n,max(prev,result[k][1]*(3-i)))
        result[k].append(prev)
    return result


def family(t,n,near):
    audit_masks(t,n)
    s=group(t['slices'],'book group label')
    a=group(t['adjustment'],'book masks')
    rows=[]
    values={}
    dates=[s['A','year',y]['dates'] for y in YEARS]
    for k,b in MAIN.items():
        assert all([s[name,'year',y]['dates'] for y in YEARS]==dates for name in (k,b))
        delta=[s[k,'year',y]['net']-s[b,'year',y]['net'] for y in YEARS]
        values[k]=[round(v*U) for v in delta]
    for size in (128,16):
        for k,(obs,raw,joint,holm) in masks(values,dates,size).items():
            r=a[k,size]
            near(r['observed'],D(obs.numerator)/obs.denominator/U)
            assert raw==r['n'] and joint==r['nmax'] and D(holm)/size==r['holm']
            assert r['search']==min(1,D(raw*n)/size)
            rows.append([k+'−'+MAIN[k],size,fmt(r['observed']*10000,6),raw,holm,joint,
                         fmt(r['search']),r['binary']])
    out=['# С5‑06. Годовые разности, совместные потери и концентрация','',
         '[Разбор](REPORT.md) · [Численная проверка](../audit06/evidence.py) · '
         '[Полные разности](PAIRS.md)','',
         '## Семейство трёх гипотез','',
         'По годам из slices восстановлены разности net в триллионных долях. '
         'Берём меньшее из средних двух частей на финансовую дату, здесь в б.п. '
         'Во всех трёх сравнениях одновременно меняем знаки одних и тех же лет. '
         'Для 16 масок объединены 2015–16, 2017–18, 2019–20 и отдельно 2021. '
         'Знаменатель raw, Холма и maxT равен числу масок. Поправка за поиск '
         'использует исходный raw и N = '+str(n)+'. b — минимальное целое, при котором 2ᵇ ≥ 20N.',
         '', 'Число финансовых дат по годам с 2015 по 2021 — '+', '.join(map(str,dates))+'.']
    panel(out,['Пара','Масок','На дату','raw','Холм','maxT','Поиск','b'],rows)
    return out


def extremes(values):
    keys=sorted(values)
    def item(fn):
        k=fn(keys,key=values.get)
        return k+' ('+fmt(100*values[k])+')'
    return [sum(x>0 for x in values.values()),item(min),item(max)]


def concentration(t,n,near):
    out=family(t,n,near)
    out+=['## Изменение к дневному контролю и к вечеру','',
          'По финансовым датам. Разность после комиссии в п.п. Показаны все годы, '
          'числа строго положительных вкладов и крайние вклады бумаг и месяцев. '
          'Для MTLR приведён отдельный вклад, бумага остаётся везде.']
    s=group(t['slices'],'book group label')
    diff=group(t['differences'],'a b part')
    years,parts,deletions=[],[],[]
    ty=group(t['ticker_year'],'book year t')
    for k,b in PAIRS:
        def section(field):
            d={v:r['net']-s[b,field,v]['net'] for (book,cat,v),r in s.items() if (book,cat)==(k,field)}
            assert set(d)=={v for book,cat,v in s if (book,cat)==(b,field)}
            near(sum(d.values()),diff[k,b,'R']['net'])
            return d
        yearly,names,months=map(section,['year','t','month'])
        assert len(names)==17 and set(yearly)==set(YEARS)
        pair=k+'−'+b
        years.append([pair,*[fmt(100*yearly[y]) for y in YEARS],fmt(100*sum(yearly.values()))])
        parts.append([pair,*extremes(names),fmt(100*names['MTLR']),len(months),*extremes(months)])
        for p,yy in [('R1',YEARS[:4]),('R2',YEARS[4:])]:
            full=diff[k,b,p]['net']
            near(full,sum(yearly[y] for y in yy))
            dy=[full-yearly[y] for y in yy]
            dt=[full-sum(ty[k,y,i]['net']-ty[b,y,i]['net'] for y in yy) for i in names]
            near(sum(dt),16*full)
            def stats(z):
                return [str(sum(v>0 for v in z))+'/'+str(len(z)),fmt(min(z)*100),fmt(max(z)*100)]
            deletions.append([pair,p,fmt(full*100),*stats(dy),*stats(dt)])
    panel(out,['Разность',*YEARS,'Всего'],years)
    panel(out,['Разность','+ бумаг','Мин.','Макс.','MTLR','Мес.','+ мес.','Мин.','Макс.'],parts)
    out+=['## Вычёркивание вклада в неизменной книге','',
          'Доля положительных остатков в виде счёта, минимум и максимум в п.п. '
          'Из разности своей части вычитается один год либо одна бумага, '
          'без изменения остальных весов. Пересборка ячеек условного сравнения '
          'показана отдельно в [SUPPORT](SUPPORT.md).']
    panel(out,['Разность','Часть','Все','Годы +','Мин.','Макс.','Бумаги +','Мин.','Макс.'],deletions)
    out+=['## Синхронность и общие убытки','',
          'В каждой паре отдельно финансовые даты, активность обоих в течение одной даты '
          'и фактическое пересечение удержаний внутри дня. Совместный убыток требует '
          'отрицательного net каждой книги на общей дате. Вклады за такие дни в п.п. '
          'Прочерк означает отсутствие оценки корреляции.']
    risk=group(t['risk'],'a b part basis')
    rows=[]
    for k,b in PAIRS:
        for basis in ('calendar','active','overlap'):
            left=(k,b,'R',basis)
            direct=left in risk
            u,v=(k,b) if direct else (b,k)
            r=risk[u,v,'R',basis]
            for f in ('n','joint_losses','loss_a','loss_b'):
                near(r[f],sum(risk[u,v,p,basis][f] for p in PARTS))
            assert 0<=r['joint_losses']<=r['n']
            order='ab' if direct else 'ba'
            rows.append([k,b,basis,r['n'],fmt(r['corr']),r['joint_losses'],
                         *[fmt(100*r['loss_'+i]) for i in order]])
    panel(out,['Первая','Вторая','Сетка','Даты','Корр.','Обе < 0','Первая','Вторая'],rows)
    out+=['## Вклад убытков нескольких бумаг','',
          'Синхронный день означает минимум три бумаги с отрицательным net в этой книге. '
          'Вклад за эти дни включает остальные бумаги. Отдельно дана просадка суммы '
          'по финансовым датам и её разложение за тот же интервал. Это другой показатель, '
          'чем средняя просадка отдельных бумаг из [таблицы целей](TABLES.md).']
    rows=[]
    for k in [*CENTRES,'E_REF']:
        days=[q for (b,g,v),q in s.items() if b==k and g=='sync' and v=='1']
        v,=selected(t['dd'],book=k,t='EW')
        near(v['dd'],v['sync']+v['other'])
        rows.append([k,count(days,'dates'),fmt(total(days,'net')*100),
                     *[fmt(100*v[z]) for z in ('dd','sync','other')]])
    panel(out,['Книга','Дат','Вклад','Просадка','Синхронные','Прочие'],rows)
    return document(out)


def removed(t,near):
    out=['# С5‑06. Состав и цена изменения книги','',
         '[Разбор](REPORT.md) · [Деньги](PAIRS.md) · [Сверка](VERIFY.md)','',
         '## Что изменилось в сделках','',
         'Для 25 обязательных сопоставлений ключ включает бумагу, дату решения и тип. '
         'Общие сделки имеют одинаковые вход и выход. В остальных группах показано '
         'число входов. Знак вклада потерянных сделок учитывает их исключение. '
         'Разности по дате покупки в п.п. У снятия знак соответствует разности '
         'списанных сумм. ΔK равно Δnet по дате покупки за вычетом этой суммы.']
    from audit06.paths import PRIMARY
    diff=group(t['differences'],'a b part')
    rows=[]
    for k,b in PRIMARY:
        for p in PARTS:
            items=selected(t['moves'],a=k,b=b,part=p)
            r=diff[k,b,p]
            groups=[selected(items,state=q) for q in ('COMMON','MOVED','ADDED','LOST')]
            assert sum(map(len,groups))==len(items)
            out5=total(items,'out_unique_5')+total(items,'out_common_5')
            near(r['entry_net']-out5,r['k'])
            near(sum(total(g,'net') for g in groups),r['entry_net'])
            rows.append([k+'−'+b,p,*map(count,groups),*[fmt(100*total(g,'net')) for g in groups],
                         *[fmt(100*v) for v in [r['entry_net'],out5,r['k']]]])
    panel(out,['Пара','Часть','Общ.','Сдвиг','Новые','Потери','Общ.','Сдвиг','Новые',
               'Потери','Δnet','Снятия','ΔK'],rows)
    out+=['## Расхождение с суммой двух отдельных книг','',
          'Везде совмещённая книга минус день и исходный вечер по отдельности. '
          'Изменения числа входов, смены статуса заявки и денежные расхождения в п.п. '
          'Отдельные суммы не задают исполнимого общего портфеля. Плата за загрузку '
          'включается в X один раз. Влияние нового порядка снятий относится к K.']
    clock=group(t['clock'],'book part')
    tail=group(t['tail'],'book top')
    rows=[]
    for k in DAY:
        names=['E_'+k,k,'E_REF']
        def gap(f):
            v=[sum(clock[b,p][f] for p in PARTS) for b in names]
            return v[0]-v[1]-v[2]
        comp=selected(t['composition'],book=k)
        net=gap('net')
        near(net,total(comp,'net'))
        near(gap('x'),net-gap('funding'))
        near(gap('k'),net-gap('entry_out'))
        changes=[count([r for r in comp if r['kind']==kind and r['combined']!=r['alone']])
                 for kind in ('DAY','NIGHT')]
        rows.append([names[0],gap('n'),*changes,*[fmt(v*100) for v in
                     [net,gap('funding'),gap('x'),gap('entry_out'),gap('k')]]])
    panel(out,['Книга','Δвходов','Смена днём','Вечером','Δnet','Плата','ΔX','Снято','ΔK'],rows)
    out+=['## Единое ранжирование','',
          'По всей части разработки. Рядом число исключений и их вклад в п.п. '
          'в совместной книге и в двух отдельных книгах вместе.']
    rows=[]
    for k in DAY:
        for pct in (1,5,10):
            e,d,r=[tail[b,pct] for b in ('E_'+k,k,'E_REF')]
            merged=e['removed']
            apart=d['removed']+r['removed']
            rows.append(['E_'+k,pct,e['n'],d['n']+r['n'],fmt(merged*100),
                         fmt(apart*100),fmt((merged-apart)*100)])
    panel(out,['Книга','Доля, %','Вместе','Раздельно','Снято вместе','Раздельно','Δ'],rows)
    return document(out)


def mean(rows,key,scale=1):
    m=count(rows,key+'_n')
    return total(rows,key+'_sum')*scale/m if m else None


def route(rows):
    if not count(rows):
        return [0]+['—']*10
    n=count(rows)
    before=mean(rows,'before',10000)
    gap=mean(rows,'gap',10000)
    sold=count(rows,'holding_n')
    net=mean(rows,'net',10000)/UNIT
    fee=D(5)*(n+sold)/n
    return [n,*[fmt(v,3) for v in (mean(rows,'closing',10000),gap,before-gap,before,
            mean(rows,'queue',10000))],sold,*[fmt(v,3) for v in
            (mean(rows,'holding',10000),net+fee,fee,net)]]


def path(t,near):
    out=['# С5‑06. Наблюдавшийся разрыв и движение после покупки','',
         '[Разбор](REPORT.md) · [Сопоставление](MATCH.md) · [Сигналы](../CARD06.md)','',
         '## На один номинал дневной покупки','',
         'Первые изменения и I→S — средние логарифмы отношений цен × 10 000. '
         'Ожидание с закрытия 12 до исполнения входит в O→I. I→S определено '
         'только при продаже. Три последних столбца — проводки на все входы '
         'в б.п. номинала, включая ещё открытые. Движение до I не начислено. Выборка обусловлена будущей относительно O покупкой. Сравнение не оценивает доход от более раннего входа.']
    rows=[]
    for k in DAY+['E_'+v for v in DAY]:
        for p in (*PARTS,'R'):
            selector={} if p=='R' else dict(part=p)
            q=selected(t['path'],book=k,**selector)
            z=selected(t['components'],book=k,kind='DAY',**selector)
            assert count(q)==count(z)
            near(total(q,'net_sum'),total(z,'net')*17)
            near(UNIT*(count(q)+count(q,'holding_n'))*D('0.0005')/17,total(z,'fee'))
            near(total(z,'net')+total(z,'fee'),total(z,'gross'))
            rows.append([k,p,*route(q)])
    heading=['Входы','47→P','P→O','O→I','P→I','Ожид.','Продано','I→S','До платы','Плата','net']
    panel(out,['Книга','Часть',*heading],rows)
    out+=['## По условиям наблюдения','',
          'Каждый признак делит собственную совокупность дневных покупок на две группы. '
          'Приведена группа с указанным значением. Выплата означает запись '
          'по бумаге в текущую дату, известную при разборе. Разделение по выходным '
          'и пропущенным будням может пересекаться.']
    rows=[]
    for k in MAIN:
        q=selected(t['path'],book=k)
        for f,l,r in [('early','С 10:00','До 10:00'),('paid','Без выплаты','Выплата'),
                      ('skip','Нет пропуска будней','Пропуск будней'),
                      ('weekend','Без выходных','После выходных'),('shift','Одна шкала','Смена шкалы')]:
            for i,label in enumerate((l,r)):
                rows.append([k,label,*route(selected(q,**{f:i}))])
    panel(out,['Книга','Группа',*heading],rows)
    out+=['## Длительность и момент продажи','',
          'Первые три длительности в минутах от конца 47 к P, от P к O и от O к 10:00. '
          'Два следующих столбца считают совпавшие цены при различных временах. '
          'Первый проход — среднее время от O до первого пересечения P снизу '
          'между закрытиями 1…6 только при наличии такого пересечения. '
          'Срок и пропуски после входа — средние по проданным. Учтены фактические '
          'наблюдения от покупки до продажи без бара выхода, пропуски по будням 10:00–19:00.']
    rows=[]
    for k in CENTRES:
        for p in PARTS:
            q=selected(t['timing'],book=k,part=p)
            def same(at,key):
                return count([x for x in q if not x[at] and x[key]])
            rows.append([k,p,count(q),*[fmt(mean(q,f),2) for f in ('prev_minutes','gap_minutes','opening_minutes')],
                         same('at_core','same_p'),same('at_start','same_o'),count(q,'hit_minutes_n'),
                         *[fmt(mean(q,f),2) for f in ('hit_minutes','wait_minutes','visited','hold_minutes','missed')]])
    panel(out,['Книга','Часть','Входы','47→P','P→O','O→1','47=P','O=1','Проходы','Первый',
               'Ожид.','Бары','Срок','Пропуски'],rows)
    rows=[]
    for k in [*CENTRES,'E_REF']:
        for p in PARTS:
            for kind in (['DAY'] if k in MAIN else ['NIGHT'] if k=='E_REF' else ['DAY','NIGHT']):
                z=selected(t['delay'],book=k,part=p,kind=kind)
                source=selected(t['reserve'],book=k,part=p,kind=kind)
                assert count(z)==count(source)
                reason=' '.join(k+'='+str(count(selected(z,reason=k))) for k in sorted({v['reason'] for v in z}))
                def sale(name):
                    return count(selected(z,sale=name))
                sold=[sale(f) for f in ('ON_TIME','LATE_BEFORE_1750','LATE_AT_1750',
                                         'LATE_AFTER_1750','NEXT_DATE','RIGHT_EDGE')]
                assert sum(sold)==count(source,'wanted')
                rows.append([k,p,kind,count(z),reason or '∅',*sold])
    out+=['## Заявки по статусам и состоявшиеся покупки по сроку выхода','',
          'Продажи относительно планового срока. При опоздании на той же дате '
          'показано положение относительно 17:50. Следующая дата и цензура вынесены отдельно.']
    panel(out,['Книга','Часть','Тип','Все','Результат','В срок','До','Ровно','Позже','Иная дата','Край'],rows)
    return document(out)


def difference(left,right,f,scale):
    if left[f] is None or right[f] is None:
        return '—'
    return fmt((left[f]-right[f])*scale,3)


def matching(t,near):
    out=['# С5‑06. Разница состава до и после сопоставления','',
         '[Правила](../CONTRAST06.md) · [Охват](SUPPORT.md) · [Разбор](REPORT.md)','',
         'В каждой строке показано среднее выбранных минус остальных купленных '
         'контролей. Сначала исходный состав, затем пересечение с общими весами. '
         'G без знака и со знаком в б.п. к P. Изменения цен и расстояния до '
         'уровней — логарифмы × 10 000. Срок в минутах и движение I→S только '
         'при продаже, по своей массе в каждой стороне. Net на номинал в б.п. '
         'по всем покупкам. Прочерк означает отсутствие оценки. Условия охвата '
         'приведены в SUPPORT, малые группы здесь только для проверки причин.']
    profiles=group(t['shapes'],'book part side weighted')
    fields=['abs_gap','signed_gap','prior_width','local_width','to_six','to_twelve',
            'dp','du','dv','dw','queue','hold_minutes','holding','net']
    rows=[]
    for (k,p),q in sorted(group(t['support'],'book part').items()):
        for weight in (False,True):
            x,y=[profiles[k,p,i,weight] for i in [1,0]]
            for z in [x,y]:
                if z['n']:
                    near(z['before'],z['gap']+z['to_twelve']+z['queue'])
                    near(z['to_six'],z['pre_open']+z['first']+z['hour'])
            if q['weight'] and weight:
                near((x['net']-y['net'])/UNIT,q['contrast'])
            factors=[1,1]+[10000]*9+[1,10000,D(10000)/UNIT]
            assert len(factors)==len(fields)
            rows.append([k,p,'После' if weight else 'До',
                         *[difference(x,y,k,m) for k,m in zip(fields,factors)]])
    assert len(rows)==160
    panel(out,['Отбор','Часть','Слой','G','Со знаком','Ширина e','7…10','O→6','O→12','Z/P',
               'Z/U','Z/V','Z/W','Ожид.','Срок','I→S','net'],rows)
    out+=['## Что осталось от заявок контроля','',
          'Недоступное исполнение контроля учитывается перед структурными отсечениями. '
          'Показаны все структурные причины с ненулевой численностью. Занятость '
          'проверяется после них. Нулевой гэп и достижимость при фиксировании '
          'экстремумов 11 и 12 входят в выборку, не увеличивая её. Последняя проверка '
          'относится только к A_Q, B_Q, C_Q.']
    rows=[]
    for (k,p),q in sorted(group(t['support'],'book part').items()):
        losses={v['cause']:v['n'] for v in selected(t['stages'],book=k,part=p)}
        def n(k):
            return losses.get(k,0)
        denied=sum(v for key,v in losses.items() if key.startswith('CONTROL_'))
        other=sorted(key for key in losses if not key.startswith('CONTROL_') and key not in
                     ('INPUT','NO_CONTROL','zero','fixed','BUSY','SAMPLE'))
        sample=n('SAMPLE')
        initial=count(selected(t['delay'],book=q['control'],part=p,kind='DAY'))
        assert initial==denied+sum(n(key) for key in other)+n('BUSY')+sample
        assert sample==q['raw0_n']+q['raw1_n']
        rows.append([k,p,initial,denied,' '.join(key+'='+str(n(key)) for key in other) or '∅',
                     n('BUSY'),sample,n('zero'),n('fixed') if q['label'].endswith('_Q') else '—',
                     sample-q['matched0_n']-q['matched1_n']])
    panel(out,['Отбор','Часть','Заявки','Без покупки','Причины','Занято','Выборка','O=P',
               'Фикс.','Без пары'],rows)
    return document(out)


def readiness(t,near):
    from json import loads
    out=['# С5‑06. Готовность входа и резерв','',
         '[Разбор](REPORT.md) · [Воронка](SUPPORT.md) · [Путь](PATH.md)','',
         '## Препятствия и состояния к подаче','',
         'Счёт в ключах бумага × будний день до отбора. Строки пересекаются. '
         'Раннее открытие — до 10:00. Наличие выплаты установлено задним числом. '
         'Признак запрета на 12 проверяется до подачи независимо от наличия цены на 14.']
    windows=[selected(t['windows'],part=p) for p in PARTS]
    rows=[]
    for f in ('n short_own lost_common weekend_own extra_own one early outside_e outside_f evening_e '
              'evening_f zero zero_e zero_f shift paid weekend skip missed weekdays_end ban seen12 '
              'free12 opening_without_one changed_price changed_band changed_grid changed_cross changed_ready').split():
        rows.append([f,*[count(w,f) for w in windows]])
    panel(out,['Признак','R1','R2'],rows)
    d,=t['dividends']
    out+=[f"Событий выплат {d['payouts']}, с наблюдаемой ценой {d['yields']}, "
          f"без неё {d['missing']}. Смена шкалы затронула {count(t['units'],'adjusted')} записей.",
          '', '## На готовых наблюдениях','',
          'По каждому условию доли не складываются. Для позиций A/B/C ниже указан '
          'набор одновременно выполненных дневных условий в этом порядке.']
    facts={}
    for p in PARTS:
        def tally(key,fn):
            return sum(r['n'] for r in selected(t['gap'],key=key,part=p) if fn(*loads(r['value'])))
        items={}
        for i,k in enumerate(['L','P','U','W']):
            for value,op in [(-1,'<'),(0,'='),(1,'>')]:
                items['O '+op+' '+k]=tally('opening',lambda *v:v[i]==value)
        items['Есть пересечение P снизу']=tally('recovery',lambda one,hit,num,six:hit>0)
        items['Два и более']=tally('recovery',lambda one,hit,num,six:num>1)
        items['Первое закрытие выше P, потом пересечение']=tally('recovery',lambda one,h,n,s:one>0 and n>0)
        items['Пересечение при c₁ ≤ P, c₆ ≤ P']=tally('recovery',lambda one,h,n,s:one<=0 and n>0 and s<=0)
        items['Условие F']=tally('recovery',lambda one,h,n,s:one<=0 and s>0)
        for bit,code in [(1,'V'),(2,'W'),(4,'P'),(8,'U')]:
            items['Закрытие 11 выше '+code]=tally('confirm',lambda a,b:a&bit)
            items['Оба закрытия выше '+code]=tally('confirm',lambda a,b:a&b&bit)
        for combo in product([0,1],repeat=3):
            items[''.join(map(str,combo))]=tally('abc',lambda *v:v==combo)
        facts[p]=items
    panel(out,['Состояние',*PARTS],[[f,*[facts[p][f] for p in PARTS]] for f in facts['R1']])
    out+=['## От решения до исполнения','',
          'В столбце отличий — изменения решения при диагностике точной и двоичной цены. '
          'Приведены только дневные заявки. В дневной и совместной книгах используется '
          'один и тот же набор разрешений. Отказы до принятия и потери после принятия считаем отдельно.']
    rows=[]
    for k in DAY:
        for p in PARTS:
            z,=selected(t['opportunity'],book=k,part=p)
            nums=[]
            for b in [k,'E_'+k]:
                h=selected(t['delay'],book=b,part=p,kind='DAY')
                assert count(h)==z['permitted']
                ok=count(h,'accepted')
                bought=count([v for v in h if v['sale']!='NOT_FILLED'])
                nums.extend([count(h)-ok,ok-bought,count(selected(h,reason='BAN')),bought])
            rows.append([k,p,z['permitted'],z['changed'],*nums])
    panel(out,['Книга','Часть','Права','Отличия','Не принято','Не исполнено','Запрет 14','Куплено',
               'E не принято','Не исполнено','Запрет 14','Куплено'],rows)
    out+=['## Касса заявок и отказ при дефиците','',
          'Для каждого слота одна стартовая единица. Потребность в первой кассе — '
          'сумма недостач на всех принятых заявках при сохранении полной книги. '
          'Во второй показаны отказы и сумма их недостач без пополнения. '
          'Потери исполнений и отказы на заявках без покупки показаны порознь. '
          'Суммы по времени не дают размер единовременного пополнения. '
          'Последний столбец считает разные остатки перед принятыми заявками.']
    rows=[]
    for k in [*CENTRES,'E_REF']:
        for p in PARTS:
            for kind in (['DAY'] if k in MAIN else ['NIGHT'] if k=='E_REF' else ['DAY','NIGHT']):
                z=selected(t['reserve'],book=k,part=p,kind=kind)
                n,ok,buy,need,denied,lost,remain,different=[count(z,i) for i in
                   'n accepted wanted need_full reserve_denied denied strict different'.split()]
                assert 0<=denied-lost<=ok-buy and remain+lost==buy and 0<=need<=ok<=n
                rows.append([k,p,kind,ok,buy,need,fmt(total(z,'full_deficit')),denied,
                             fmt(total(z,'reserve_deficit')),lost,denied-lost,remain,different])
    panel(out,['Книга','Часть','Тип','Принято','Входы','Не хватило','Сумма','Отказы','Сумма',
               'Потери','Без покупки','Осталось','Разные'],rows)
    return document(out)
