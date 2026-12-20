"""Generate monetary and support tables from the released projections, with explicit missingness."""
from collections import Counter
import json
from decimal import Decimal as D
from fractions import Fraction
from aggregate import group
from effects import DAY,KINDS,PART,PRE,index,total

NAMES=['REF118','E_REF',*DAY,*['E_'+k for k in DAY]]
CENTRES=['A','B','C','E_A','E_B','E_C']


def fmt(x,places=4):
    if x is None:
        return '—'
    if isinstance(x,str):
        return x
    if isinstance(x,Fraction):
        x=D(x.numerator)/x.denominator
    x=D(x)
    text=f'{x:.{places}f}'
    if D(text)==0:
        text=f'{x:.3E}' if x else '0'
    return text.replace('.',',').replace('-','−')


def panel(lines,header,rows):
    n=len(header)
    lines += ['','| '+' | '.join(header)+' |','|---|'+'---:|'*(n-1)]
    for row in rows:
        assert len(row)==n,(len(row),header)
        lines.append('| '+' | '.join(map(str,row))+' |')
    lines.append('')


def document(t):
    scores=group(t['scores'],'book')
    clk=group(t['clock'],'book part')
    s=group(t['slices'],'book group label')
    ranks=group(t['tail'],'book top')
    costs=index(t['reserve'],'book part')
    outcomes=group(t['states'],'book part state')
    year=group(t['ticker_year'],'book year t')
    assert set(scores)=={(k,) for k in NAMES}
    out=['# С5‑05. Денежные результаты и состав покупок','',
         '[Разбор](REPORT.md) · [Условия](../CONTRAST05.md) · [Расчёт](../audit05/tables.py) · '
         '[Сводки](published505_R_01.jsonl)','',
         'Все вклады в п.п., доли дней и экспозиция в процентах. '
         'Результаты по календарю книги. Ранги снятия заданы на всём R. '
         'Прочерк означает отсутствие оценки.','',
         '## Цели и первичные требования','',
         'Первые пять флагов по порядку относятся к Sharpe, положительным годам, W5, '
         'просадке и мере относительно CTRL. Следующие четыре относятся к целям по '
         'Sharpe, годовой доходности, просадке и прибыльным дням. Знак + означает выполнение. '
         'Число превосходящих книг приведено внутри своей группы. У REF118 группы нет.']
    rows=[]
    for k in NAMES:
        a=scores[k,]
        fields='gate_sh gate_positive gate_w5 gate_dd gate_measure target_sh target_annual target_dd target_days'
        flags=''.join('—' if a[f] is None else '+' if a[f] else '−' for f in fields.split())
        rows.append([k,a['trades'],*[fmt(a[f]) for f in ('sh','annual','dd','days','w5','measure','exposure')],
                     flags[:5],flags[5:],int(a['dominated']) if a['dominated'] is not None else '—'])
    panel(out,['Книга','Входы','Sharpe','Год','DD','Дни','W5','Мера','Эксп.','Требования','Цели','Выше'],rows)
    out+=['## По финансовой дате и по входу','',
          'До платы — сумма тела, двух гэпов и выплат. X получен после единственного '
          'вычета ставки. У K снятие относится к части покупки, у reduced к финансовой дате. '
          'Последние два столбца показывают входы без фактического выхода и переход в R2.']
    rows=[]
    for k in NAMES:
        for p in PART:
            q=clk[k,p]
            rows.append([k,p,q['n'],fmt((q['net']+q['fee'])*100),
                *[fmt(q[f]*100) for f in ('fee','net','funding','x','k','reduced','clean')],
                q['censored'],q['rollover']])
    panel(out,['Книга','Часть','Входы','До платы','Плата','net','Ставка','X','K','reduced',
               'Без вынужденных','Край','Перенос'],rows)
    out+=['## Повтор без изменения первых прав','',
          'Последние два столбца в б.п. на купленный номинал. Порог — плата по фактически '
          'исполненным сторонам. Масса относится к своему состоянию X или Y по части покупки. '
          'Пустые группы сохранены.']
    rows=[]
    for k in CENTRES:
        for p in PART:
            for state in ('X','Y'):
                q=outcomes[k,p,state]
                rows.append([k,p,state,q['n'],q['dates'],q['stocks'],
                     *[fmt(q[f]*100) for f in ('gross','fee','net')],fmt(q['unit']),fmt(q['hurdle'])])
    panel(out,['Книга','Часть','Состояние','Входы','Даты','Бумаги','До платы','Плата','net','На вход','Порог'],rows)
    out+=['## Потребность и отказы без пополнения','',
          'Исходная потребность учитывает нехватки до отмен. Остальные потери разделены '
          'по исходным покупкам. Пропало право — отказ уже в первой попытке. Свой отказ — '
          'недостаточный остаток при наличии права. Осталось — число покупок, которые '
          'могли пройти при отказе. Сумма net таких покупок приведена справочно.']
    rows=[]
    for k in ['E_REF','N','E_N','M','E_M',*CENTRES]:
        for p in PART:
            for kind,state in [('FIRST','-'),('AGAIN','X'),('AGAIN','Y'),('NIGHT','-')]:
                if (kind=='NIGHT' and not k.startswith('E_')) or (k=='E_REF' and kind!='NIGHT'):
                    continue
                q=[z for z in costs[k,p] if z['kind']==kind and z['state']==state]
                fields='accepted need_full different reserve_denied wanted wanted_lost own_denial strict'.split()
                rows.append([k,p,kind if state=='-' else state,*[int(total(q,f)) for f in fields],
                             fmt(total(q,'retained_net')*100)])
    panel(out,['Книга','Часть','Попытка','Принято','Нехватки','Остатки различны','Отказ резерва',
               'Покупки','Пропало право','Свой отказ','Осталось','Их net'],rows)
    out+=['## Годы и лучшие сделки','',
          'Годовые net по финансовой дате. Последние три столбца показывают суммы снятия '
          'на полном R. Вклад MTLR сохранён в каждом итоге.']
    rows=[]
    for k in NAMES:
        v=[s[k,'year',str(y)]['net'] for y in range(2015,2022)]
        m=sum(year[k,str(y),'MTLR']['net'] for y in range(2015,2022))
        discard=[ranks[k,p]['removed'] for p in (1,5,10)]
        rows.append([k,*[fmt(d*100) for d in [*v,sum(v),m,*discard]]])
    panel(out,['Книга',*map(str,range(2015,2022)),'R','MTLR','1%','5%','10%'],rows)
    assert len(out)<=500
    return '\n'.join(out)+'\n'


def coverage(t,stats):
    rows=[]
    panel4=[]
    out=['# С5‑05. Условные сравнения после сопоставления','',
         '[Условия](../CONTRAST05.md) · [Сводки](published505_R_01.jsonl) · '
         '[Проверка](../audit05/effects.py)','',
         'На номинал в б.п. У двоичной строки разность 1−0. У четырёх состояний '
         'полный порядок приведён ниже. Положительные и отрицательные исходы, точный ноль, '
         'неустойчивость, недобор и отсутствие массы после изъятий считаются отдельно. '
         'Знак решён до округления. У слов «недобор» и «нет» разный смысл. '
         'В первом случае есть вес и не хватает дат или бумаг. Во втором вес нулевой.',
         '', '## Наблюдения, общая масса и даты','',
         'Порядок численностей по группам 0, 1 либо 00, 10, 01, 11. '
         'Число полных ячеек и вес приведены отдельно. '
         'Минимум по всем группам после пересечения нужен для каждой части и режима.']
    def seq(x):
        return ' / '.join(str(v) for v in x)
    def val(v):
        return fmt(v*10000) if v is not None else '—'
    def counts(a):
        return seq(a.get(k,0) for k in ('positive','negative','zero','unstable','short','absent'))
    signs={'positive':'+','negative':'−','zero':'0','unstable':'спор','short':'недобор','absent':'нет'}
    robust=[]
    for q in t['support']:
        k,p=q['book'],q['part']
        def levels(tag,field):
            return [q[f'{tag}{i}_{field}'] for i in range(q['sides'])]
        state=stats[k,p,0]['state']
        rows.append([k,p,'+' if q['required'] else '−',seq(levels('raw','n')),seq(levels('matched','n')),
                     q['cells'],q['common'],q['weight'],seq(levels('matched','dates')),
                     seq(levels('matched','tickers')),signs[state]])
        if q['sides']==4:
            v=[val(Fraction(vector[0])) for vector in json.loads(q['means'])] if q['means'] else ['—']*4
            results=[stats[k,p,j] for j in range(4)]
            panel4.append([k,p,*v,*[val(z['value'][0]) if z['value'] else '—' for z in results],
                           seq(signs[z['state']] for z in results)])
        for j,label in enumerate(['1−0'] if q['sides']==2 else ['11−10','11−01','11−00','D×J']):
            z=stats[k,p,j]
            v=z['value'] or (None,None,None)
            robust.append([k,p,label,*map(val,v),signs[z['state']],counts(z['year']),counts(z['paper'])])
    panel(out,['Сравнение','Часть','Обяз.','Было','Осталось','Ячейки','Полные','Вес','Даты','Бумаги','Статус'],rows)
    out+=['## Пересечение четырёх состояний','',
          'Средние и разности по результату контрольной сделки. Последняя разность '
          'равна 11−10−01+00. Статусы соответствуют четырём разностям по порядку.']
    panel(out,['Сравнение','Часть','00','10','01','11','11−10','11−01','11−00','D×J','Статусы'],panel4)
    out+=['## Знаки и изъятия','',
          'В столбцах изъятий по порядку плюс, минус, ноль, спор, недобор, нет массы. '
          'Три денежные оценки сохраняют предысторию, начинают сложение с нуля '
          'и суммируют точные двоичные слагаемые. У четырёх состояний все разности '
          'используют одно пересечение при каждом изъятии.']
    panel(out,['Сравнение','Часть','Разность','По книге','С нуля','Точно','Статус','Без года','Без бумаги'],robust)
    assert len(rows)==88 and len(panel4)==8 and len(robust)==112 and len(out)<=500
    return '\n'.join(out)+'\n'
