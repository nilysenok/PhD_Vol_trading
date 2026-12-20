"""Printed values from verified campaign sums. No market imports."""
from decimal import Decimal as D
from fractions import Fraction as Q
import json

from audit06.aggregate import group
from audit07.calendar_check import LEGS,DAYS,HEIGHTS
from audit07.groups import PARTS,UNIT,YEARS
from audit07.margins import comparisons,NESTED
REG=(*PARTS,'R')
PATHS=[*DAYS,*['E_'+v for v in DAYS]]
CENTRES=['A','B','C','E_A','E_B','E_C']
BOOKS=['REF118','E_REF',*PATHS]
SLOT=D(float(UNIT))


def fmt(v,k=4):
    if v is None:
        return '—'
    if isinstance(v,Q):
        v=D(v.numerator)/v.denominator
    x=D(v)
    assert x.is_finite()
    s=f'{x:.{k}f}'
    if not D(s):
        s=f'{x:.4E}' if x else '0'
    return s.replace('.',',').replace('-','−')


def flag(x):
    return '·' if x is None else '+' if x else '−'


def sign(x):
    return '·' if x is None else '+' if x>0 else '−' if x<0 else '0'


def panel(out,header,rows):
    cols=header.split()
    out+=['','| '+' | '.join(cols)+' |','|---|'+'---:|'*(len(cols)-1)]
    for row in rows:
        assert len(row)==len(cols),(header,len(row))
        assert not any('|' in str(x) or '\n' in str(x) for x in row)
        out.append('| '+' | '.join(map(str,row))+' |')
    out.append('')


def page(title):
    return ['# С5‑07. '+title,'','[Отчёт](REPORT.md) · [Единицы](UNITS.md) · '
            '[Сверка](../audit07/PUBLIC.md) · [Формулы](../audit07/panels.py)','']


def render(lines):
    assert len(lines)<=500 and max(map(len,lines))<1000
    return ('\n'.join(lines).rstrip()+'\n').encode()


def selected(rows,**key):
    return [v for v in rows if all(v[k]==x for k,x in key.items())]


def total(rows,k='n'):
    return sum((x[k] for x in rows if x[k] is not None),0)


def pp(x):
    return fmt(D(x)*100/17)


def unit(x,n):
    return fmt(D(x)*10000/(n*SLOT)) if n else '—'


def close(a,b):
    assert abs(D(a)-D(b))<D('2e-12'),(a,b)


def levels(t):
    out=page('Денежные итоги')
    out+=['За год, просадка, прибыльные дни и экспозиция в процентах. '
          'Пять требований по порядку — Sharpe, положительные годы, W5, просадка и мера к CTRL. '
          'Четыре цели — Sharpe, доходность, просадка и прибыльные дни. '
          'В последней колонке число превосходящих книг своей семьи. Точка означает отсутствие оценки.']
    rows=[]
    for q in t['scores']:
        rows.append([q['book'],q['trades'],*[fmt(q[k]) for k in ('sh','annual','dd','days','w5','measure','exposure')],
            ''.join(flag(q['gate_'+k]) for k in ('sh','positive','w5','dd','measure')),
            ''.join(flag(q['target_'+k]) for k in ('sh','annual','dd','days')),
            '—' if q['dominated'] is None else int(q['dominated'])])
    panel(out,'Книга Покупки Sharpe Год DD Дни W5 Мера Эксп. Требования Цели Выше',rows)
    out+=['## По финансовой дате и части покупки','',
        'Деньги в п.п. портфеля. K со снятием по части покупки, reduced по дате списания. '
        'Край и перенос в сделках.']
    rows=[]
    for q in t['clock']:
        rows.append([q['book'],q['part'],q['n'],fmt((q['net']+q['fee'])*100),
                    *[fmt(q[k]*100) for k in ('fee','net','funding','x','k','reduced','clean')],
                    q['censored'],q['rollover']])
    panel(out,'Книга Часть Входы Вал Комиссия net Плата X K reduced Clean Край Перенос',rows)
    out+=['## По годам','', 'Вклад net по финансовым датам в п.п. портфеля.']
    cut=group(t['slices'],'book group label')
    rows=[]
    for k in BOOKS:
        rows.append([k,*[fmt(cut[k,'year',str(y)]['net']*100) for y in range(2015,2022)],
                     fmt(cut[k,'total','R']['net']*100)])
    panel(out,'Книга 2015 2016 2017 2018 2019 2020 2021 R',rows)
    out+=['## Семья трёх разностей','',
          'Средняя разность net на финансовую дату худшей части в б.п. '
          'Сравнения A−AJ, B−BY, C−Q. L — число общих масок.']
    panel(out,'Идея L Средняя n nmax Исходная maxT Холм N Поиск b',
          [[q['book'],q['masks'],fmt(q['observed']*10000,7),q['n'],q['nmax'],
          *[fmt(q[k],7) for k in ('raw','maxT','holm')],q['N'] or '—',fmt(q['search']),
          q['binary'] or '—'] for q in t['adjustment']])
    out+=['## Совместные требования','',
          'Тесты — число достаточных из обязательных. Годы — решение после поочерёдного изъятия лет. '
          'День проверяет собственные net и X одиночной книги. Деньги — полный список денежных пар. '
          'Причины отказа могут сочетаться.']
    rows=[]
    for q in t['stage']:
        rows.append([q['book'],q['part'],f"{q['sufficient']}/{q['eligible']}",q['required'],
          f"{q['year_sufficient']}/{q['year_eligible']}",q['years'],flag(q['day']),flag(q['money']),
          q['failed'] or '—',q['no_fills'] or '—',q['decision'],q['combined_status']])
    panel(out,'Книга Часть Тесты Условие Изъятия Годы День Деньги Отказ Нет_входа Решение Итог',rows)
    return render(out)


def conditional(t):
    out=page('Сопоставление на купленных основаниях')
    out+=['Номер стороны соответствует признаку 0 или 1. До и после пересечения указаны покупки, '
          'даты и бумаги через косую черту. W — сумма меньших численностей по общим ячейкам. '
          'Три знака соответствуют вычитанию накоплений, сложению с нуля и сумме точных двоичных проводок. '
          'Точка и прочерк означают отсутствие оценки. Разности после входа в б.п. на номинал.']
    rows=[]
    cash=[]
    shapes=group(t['shapes'],'book part side stage')
    complete=group(t['complete'],'book part')
    for r in t['support']:
        k,p=r['book'],r['part']
        c=complete[k,p]
        missing=selected(t['exclusions'],book=k,part=p)
        stages={}
        for phase in ('before','kept','lost','weighted'):
            pair=[shapes[k,p,i,phase] for i in (0,1)]
            values=[]
            for q in pair:
                v=[Q(q['nominal_'+f])*10000 if q['n'] else None for f in ('gross','fee','money','rf','x')]
                if q['n']:
                    assert v[2]-v[3]==v[4]
                values.append(v)
            stages[phase]=values
            cash.append([k,p,phase,*[q['n'] for q in pair],
                         *[fmt(x) for side in values for x in side]])
        signs=lambda q:''.join(sign(q[x]) for x in ('sign','fresh','exact'))
        desc=lambda s,i:'/'.join(str(r[s+str(i)+'_'+f]) for f in ('n','dates','tickers'))
        net=x=None
        if r['weight']:
            v,w=stages['weighted']
            net,x=w[2]-v[2],w[4]-v[4]
            ratio=json.loads(r['contrasts'])[0]['ratios'][0]
            assert net==10000*Q(*map(int,ratio))
            assert sign(net)==sign(r['sign'])
        else:
            assert r['contrasts'] is None and r['sign'] is None
        def coverage(names):
            group_rows=[q for q in missing if (q['excluded'] in YEARS[p])==names]
            assert len(group_rows)==(len(YEARS[p]) if names else 17)
            return '/'.join(str(sum(1 for q in group_rows if q['status']=='SUPPORTED' and
                sign(q['sign'])==s)) for s in ('+','0','−'))
        rows.append([k,p,'да' if r['required'] else 'доп.',desc('raw',0),desc('raw',1),
            desc('matched',0),desc('matched',1),r['weight'],flag(r['status']=='SUPPORTED'),
            signs(r),fmt(net,6),fmt(x,6),c['weight'],signs(c),coverage(True),coverage(False)])
    out+=['Последние колонки показывают W и знаки на полных окнах и число достаточных изъятий '
          'с положительным, нулевым и отрицательным исходным знаком. Число изъятий по годам 4/3, '
          'по бумагам 17. Остальные не достигли порога.']
    panel(out,'Метка Часть Условие До₀ До₁ После₀ После₁ W Хватает Знаки D ΔX Wп Знакип Годы Бумаги',rows)
    out+=['## Абсолютные уровни','',
          'В б.п. на номинал. До пересечения — before, оставшиеся до выравнивания — kept, исключённые '
          'ячейки — lost, одинаковая масса — weighted. Числа покупок до перевзвешивания. '
          'Вал и комиссия до накопления, net по исходным проводкам, П — плата за загрузку, X после неё.']
    panel(out,'Метка Часть Стадия n₀ n₁ Вал₀ К₀ net₀ П₀ X₀ Вал₁ К₁ net₁ П₁ X₁',cash)
    return render(out)


def windows(t):
    out=page('Доступные окна и последовательность решения')
    out+=['## Фактическое покрытие','',
          'По будним ключам бумага × дата. Дни — суммарное число сессий в окнах с повторами '
          'между решениями. Без ядра включает отсутствие собственной сессии. '
          'Короткие имеют от 1 до 46 баров. W, M — календарные неделя и месяц, '
          'WR, MR — окна равной длины до вчерашнего закрытия.']
    rows=[]
    limits=[]
    changes=[]
    for p in PARTS:
        w=selected(t['windows'],part=p)
        for q in ('w','wr','m','mr'):
            rows.append([p,q.upper(),total(w),*[total(w,q+'_'+k) for k in ('empty','days','no_own','no_core','short')]])
        for q in ('w','m'):
            changes.append([p,q.upper(),*[total(w,q+'_'+k) for k in
                           ('same','replaced','paired','new_high','new_low','new_close','new_pivot','new_hi0','lost_hi0')]])
        for v in selected(t['barriers'],part=p):
            if v['step'] is not None:
                limits.append([p,int(v['step']),v['cause'],v['total'],v['failures'],v['lost'],v['left']])
    panel(out,'Часть Окно Ключи Пустые Дни Без_сессии Без_ядра Короткие',rows)
    out+=['Окна с тем же календарём, суммарное число выпавших сессий, сравнимые цены и число '
          'изменений уровней. В двух последних колонках смена первой метки максимума и её выпадение.']
    panel(out,'Часть Окно Совп. Выпало Пары High Low Close Pivot Метка Выпала',changes)
    out+=['## Причины и порядок потерь','',
        'Все отказы по причине допускают пересечения. Первые — только впервые потерянные ключи.']
    panel(out,'Часть Шаг Причина Всего Отказы Первые Осталось',limits)
    times=[]
    controls=[]
    for p in PARTS:
        def distribution(k):
            return [(json.loads(r['value']),r['n']) for r in selected(t['gap'],key=k,part=p)]
        for name in HEIGHTS:
            slots=distribution('time_'+name)
            values=[sum(n for x,n in slots if x[4]==j) for j in range(7)]
            assert sum(values)==sum(n for _,n in slots)
            times.append([p,name,sum(values),sum(n for x,n in slots if x[0]>0),sum(n for x,n in slots if x[1]>0),
                          *values,sum(n for x,n in slots if x[8])])
        for k,r in zip('ABC','W T M'.split()):
            data=distribution('change_'+k)
            controls.append([p,k,r,*[sum(n for z,n in data if ok(z)) for ok in (
                lambda z:z[1],lambda z:z[2],lambda z:z[3] and z[4],lambda z:z[3] and not z[4],
                lambda z:z[4] and not z[3],lambda z:z[5] is True,lambda z:z[5] is None)]])
    out+=['## Закрытия и решение','',
          'Ценовая готовность до запрета. Два открытия показаны отдельно. j — первое закрытие '
          'строго над уровнем, 0 при отсутствии. В Q нужен следующий бар и удержание к шестому.']
    panel(out,'Часть Уровень Готово O>H O₁>H j0 j1 j2 j3 j4 j5 j6 Q',times)
    out+=['При замене календарного окна окном той же длины приведены совпадения дат и уровня, '
          'общие и уникальные признаки. В последних колонках совпадение уровня с прежним '
          'и отсутствие прежней оценки.']
    panel(out,'Часть Центр Уровень Даты Цена Оба Центр_один Замена_одна Совпало Нет_оценки',controls)
    out+=['## Возврат к порогу и месячная граница','',
        'Среди ценовых признаков до запрета. Совместное условие Q и уровня T ниже U выделено '
        'у B. Основание BY требует также закрытия 1 не выше T. Удержание до j дополнительно '
        'к первому возврату. В C при M≤U итог следует из Q. Пересечение BR и B2 учитывается отдельно.']
    rows=[]
    for p in PARTS:
        def seen(tag,rule):
            return sum(r['n'] for r in selected(t['gap'],key=tag,part=p) if rule(json.loads(r['value'])))
        rows.append([p,seen('B',lambda x:x[0]),seen('B',lambda x:x[0] and x[1]),
                     seen('B',lambda x:x[8]),seen('B',lambda x:x[7]),
                     seen('B',lambda x:x[7] and x[6]),
                     seen('C',lambda x:x[0] and x[1]),seen('C',lambda x:x[0] and not x[1] and x[6]),
                     seen('BR_B2',lambda x:x[0] and x[1]),seen('BR_B2',lambda x:x[0] and not x[1]),
                     seen('BR_B2',lambda x:x[1] and not x[0])])
    panel(out,'Часть Q Q_и_T<U BY B Удержание C_при_M≤U C_при_M>U Оба Только_BR Только_B2',rows)
    out+=['## Исполнение дневного входа','',
          'Признак до запрета, запрет на закрытии 6, право, занятость, подача, запрет на открытии 8, '
          'истечение и незавершённый приказ, покупки, продажи и незакрытые позиции.']
    fields='book part ready price ban6 rights blocked submitted ban8 expired pending bought sold censored'
    panel(out,'Книга Часть Готово Признак Запрет₆ Право Занято Подано Запрет₈ Истёк Ждёт Вход Выход Край',
          [[r[k] for k in fields.split()] for r in t['funnel']])
    return render(out)


def timing(t):
    out=page('От цены до права и после него')
    out+=['Дневные покупки по части входа. Первые восемь движений — средние логарифмы в б.п. '
          'по состоявшимся покупкам. Закрытие 47 до P выделено отдельно. '
          'O — первое открытие, O₁ — открытие ядра. j — первый переход на закрытии. '
          'Вал, комиссия, net на купленный номинал включают проводки до фактического конца.']
    rows=[]
    clocks=[]
    for k in PATHS:
        for p in PARTS:
            x=selected(t['path'],book=k,part=p)
            times=selected(t['timing'],book=k,part=p)
            entry=selected(t['components'],book=k,part=p,kind='DAY')
            n=total(x)
            assert n==total(times)==total(entry)
            def value(key,scale=1,time=False):
                cuts=times if time else x
                count=total(cuts,key+'_n')
                return fmt(D(total(cuts,key+'_sum'))*scale/count) if count else '—'
            rows.append([k,p,n,*[value(f,10000) for f in ['closing',*LEGS,'before']],
                         *[unit(total(entry,f)*17,n) for f in ('gross','fee','net')]])
            clocks.append([k,p,n,value('j'),value('r'),value('above'),value('after_j'),total(x,'no7_sum'),
                    total(x,'holding_n'),value('holding',10000),value('hold_minutes',1,True),
                    total(x,'noon_n'),value('noon',10000),total(x,'after_noon_n'),value('after_noon',10000)])
    panel(out,'Книга Часть n 47→P P→O O→O₁ O₁→j j→j+1 j+1→6 Очередь P→I Вал К net',rows)
    out+=['## Срок и промежуточный уровень','',
          'j и r в номерах баров. Выше — число закрытий над уровнем, далее — после первого. '
          'Без7 — пропуски адреса 7. Срок в минутах по закрытым. '
          'Логарифмы в б.п. до и после открытия 12:10 имеют отдельные знаменатели. '
          'Это сопоставление участков цены при уже состоявшемся входе.']
    panel(out,'Книга Часть n j r Выше Далее Без7 Продано Ход Срок n₁ До_12:10 n₂ После',clocks)
    out+=['## Ограничение остатком','',
          'По очереди входа и виду. Без пополнения сохраняется только исходная заявка, '
          'для которой хватает резерва. В отказах по резерву учитываются возможные отмены. '
          'Сумма полных дефицитов по исходному пути дана в слотах. Остаточный net — в п.п. портфеля.']
    rows=[]
    for k in BOOKS[1:]:
        for p in PARTS:
            for kind in (['DAY','NIGHT'] if k.startswith('E_') and k!='E_REF' else
                         ['NIGHT'] if k=='E_REF' else ['DAY']):
                z=selected(t['reserve'],book=k,part=p,kind=kind)
                n,accepted,wanted,strict,denied,original,refused=[total(z,f) for f in
                    ('n','accepted','wanted','strict','denied','need_full','reserve_denied')]
                assert strict+denied==wanted<=accepted<=n and denied<=refused<=accepted
                rows.append([k,p,kind,n,accepted,accepted-wanted,wanted,original,fmt(total(z,'full_deficit')),
                             refused,refused-denied,denied,strict,fmt(total(z,'retained_net')*100)])
    panel(out,'Книга Часть Вид Права Подано Отмены Вход Дефицит Сумма Отказ Из_отмен Потеря Осталось net',rows)
    return render(out)


def targets(t):
    out=page('Достаточность движения после покупки')
    out+=['Верхние оценки используют будущее при тех же входах и размерах. '
          'В каждой кампании рассматриваются только доступные открытия до фактической продажи '
          'и при цензуре возможность сохранить исходную оценку. '
          'Числитель обеих долей — число кампаний с доступной продажей, '
          'покрывающей комиссию при лучшем выходе по net. Доли к правам и доступным выходам раздельны. '
          'X>0 считает покупки с положительным остатком после предельной платы по их собственному '
          'лучшему выходу. Складывать отдельные максимумы X в достижимую книгу нельзя.']
    data=[]
    for k in PATHS:
        for p in REG:
            actual,=selected(t['targets'],book=k,part=p,axis='entry')
            raw=selected(t['maxima'],book=k,part=p)
            net=selected(raw,criterion='net')
            x=selected(raw,criterion='x')
            w,n,available=actual['rights'],actual['buys'],actual['sold_candidates']
            assert n==total(net,'buys') and total(net)==total(x)==available<=n<=w
            good=total(net,'net_positive')
            goodx=total(x,'x_positive')
            assert 0<=good<=available and 0<=goodx<=available
            data.append([k,p,w,n,available,n-available,good,
                fmt(D(good)*100/w) if w else '—',fmt(D(good)*100/available) if available else '—',
                total(net,'net_zero'),total(net,'net_negative'),goodx,actual['held_gross'],actual['held_net']])
    panel(out,'Книга Часть Права Вход Есть_выход Без_выхода net>0 %_прав %_выходов net=0 net<0 X>0 Ост.G Ост.net',data)
    out+=['## Запас к годовой цели','',
          'Деньги в п.п. портфеля. Цель 1,8 п.п. × число лет. '
          'Ночь — фактический net вечера. Δвал и Δnet — разность между верхней '
          'оценкой с фактическим вечером и целью, до и после комиссий. '
          'Δдень — та же разность без вечера после комиссий. В последних колонках '
          'требуемый вал на дневную покупку в б.п. с учётом вечера до и после комиссии. '
          'У entry группировка по началу позиции, у financial по дате начисления. '
          'Максимумы финансовых частей не складываются.']
    rows=[]
    for v in t['targets']:
        rows.append([v['book'],v['part'],v['axis'],v['buys'],v['carry'],v['censored'],pp(v['target']),
          pp(v['night_gross']-v['night_fee']),*[pp(v[f]) for f in ('gross','net','upper_gross','upper_net',
          'pre_gap','net_gap','day_only_net_gap')],fmt(v['need_gross']),fmt(v['need_paid'])])
    panel(out,'Книга Часть Дата Вход Перенос Край Цель Ночь Вал net Верх.G Верх.net Δвал Δnet Δдень Нужно Доход',rows)
    return render(out)


def exchange(t):
    out=page('Пары фактических книг')
    out+=['Начисления по финансовой дате в п.п. портфеля. Экономия — комиссия справа минус слева. '
          'Доля — её отношение к Δnet, при отрицательной разности показывает отношение сумм. '
          'Частота и качество делят Δnet по числу входов и результату на вход. '
          'Последние два столбца приводят сравнение к меньшей общей загрузке.']
    rows=[]
    strict=[]
    for r in t['exchange']:
        if r['axis']!='financial':
            continue
        def value(f):
            return pp(r[f]) if r[f] is not None else '—'
        tag=[r['a'],r['b'],r['part']]
        rows.append([*tag,r['left_n'],r['right_n'],value('gross'),value('saved'),value('delta'),
            fmt(r['ratio']),r['ratio_exact'] or '—',pp(r['left_x']-r['right_x']),*[value(k) for k in ('frequency','quality','same_net','same_x')]])
        strict.append([*tag,*[r[f+'_strict'] for f in ('left','right')],
            *[value(s+'_'+k) for s in ('left','right') for k in ('strict_net','strict_rf','strict_x')],
            pp(r['left_strict_net']-r['right_strict_net']),pp(r['left_strict_x']-r['right_strict_x'])])
    panel(out,'Слева Справа Часть n₁ n₀ Δвал Экономия Δnet Доля Дробь ΔX Частота Качество Равно.net Равно.X',rows)
    out+=['## При отказе по кассе','',
          'По тем же финансовым датам. Остались n₁ и n₀ покупок. '
          'Плата за капитал пересчитана по доступным кампаниям каждой стороны.']
    panel(out,'Слева Справа Часть n₁ n₀ net₁ Плата₁ X₁ net₀ Плата₀ X₀ Δnet ΔX',strict)
    return render(out)



def marginal(t,region):
    head=page('Группы входов за '+region)
    head+=['По части покупки и причине. В каждой ячейке сначала центр, затем контроль. '
          'Отдельно права, подача, покупка и число покупок, оставшихся при отказах по кассе. '
          'Из двух чисел после отказов нельзя восстановить точное пересечение этих списков. '
          'Номинал в слотах, время в часах, доля оборота в процентах. '
          'Деньги в п.п. портфеля, удельные уровни в б.п. на купленный номинал. '
          'П — распределённая плата. У — её уменьшение при изъятии данной группы. '
          'Эти уменьшения не суммируются. Разделение по действиям относится к полному исполнению.']
    blocks={}
    for q in selected(t['margins'],part=region,axis='entry'):
        key=tuple(q[k] for k in ('a','b','kind','state','reason_left','reason_right'))
        pair=blocks.setdefault(key,{})
        assert q['side'] not in pair
        pair[q['side']]=q
    lines=[]
    for key,pair in sorted(blocks.items()):
        a,b,kind,state,l,r=key
        assert set(pair)=={0,1} and pair[1]['book']==a and pair[0]['book']==b
        assert pair[0]['keys']==pair[1]['keys']
        if (a.removeprefix('E_'),b.removeprefix('E_')) in NESTED:
            assert state not in ('ADDED','CHANGED')
        def twins(fn):
            return '/'.join(str(fn(pair[i])) for i in (1,0))
        for v in pair.values():
            assert v['strict']<=v['n']<=v['accepted']<=v['rights']<=v['keys']
            assert v['dates']<=v['n'] and v['papers']<=v['n']
            if state=='NEITHER':
                assert v['n']==0
            if v['n']:
                close(v['nominal']/D(17),SLOT*v['n']/17)
                for f in ('net','x'):
                    close(v['unit_'+f]*v['nominal']/D(17),v[f]/D(17))
        lines.append([a,b,kind,state,l+'/'+r,pair[1]['keys'],
            *[twins(lambda v:v[f]) for f in ('rights','accepted','n','dates','papers')],
            twins(lambda v:fmt(v['nominal'],3)),twins(lambda v:fmt(D(v['minutes'])/60,1)),
            twins(lambda v:fmt(v['share']*100,2) if v['share'] is not None else '—'),
            *[twins(lambda v:pp(v[f])) for f in ('gross','fee','net','rf','x','marginal')],
            *[twins(lambda v:fmt(v['unit_'+f])) for f in ('net','x')],twins(lambda v:v['strict'])])
    pages={}
    for i in range(0,max(1,len(lines)),450):
        out=list(head)
        panel(out,'Центр Контроль Вид Группа Причины Ключи Права Подано n Дат Бумаг Номинал Часы % '
                  'Вал К net П X У net/вх X/вх Осталось',lines[i:i+450])
        if not lines:
            out+=['В данном периоде не было ключей с подачей либо правом у любой из сторон.']
        pages[f'MARGIN_{region}_{i//450+1}.md']=render(out)
    return pages


def build(t):
    pages={key+'.md':fn(t) for key,fn in [('TABLES',levels),('SUPPORT',conditional),
           ('WINDOWS',windows),('TIMING',timing),('UPPER',targets),('EXCHANGE',exchange)]}
    for r in REG:
        pages.update(marginal(t,r))
    return pages
