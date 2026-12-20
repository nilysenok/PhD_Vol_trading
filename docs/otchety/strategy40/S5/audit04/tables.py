"""Generate printable tables solely from authorized, hash-checked public S5-04 aggregates."""
from decimal import Decimal as D
from pathlib import Path
from aggregate import load,group,S5

import sys
from aggregate import FIX
CONTROL=dict(T=('Q',),A=('AT','T','Q'),B=('BI','BN','BA','T','Q'),C=('CX','CL','CH','T','Q'))
OUT=S5/'report04/TABLES.md'
MAIN=('A','B','C')
TARGET=('sh','annual','dd','days')


def fmt(x):
    if x is None:
        return '—'
    if 0<abs(x)<D('0.00005'):
        return f'{x:.3E}'.replace('.',',').replace('-','−')
    return f'{x:.4f}'.replace('.',',').replace('-','−')


def document(t):
    lines=['# С5‑04. Полные таблицы результатов','',
           '[Отчёт](REPORT.md) · [Сводки](FORMAT.md) · [Источник](published504_R_01.jsonl) · '
           '[Построение](../audit04/tables.py)','',
           'Значения показаны с четырьмя знаками. Проверки выполнены до округления. '
           'Суммы по полному периоду в п.п., годовая доходность и доля дней в процентах. '
           'Год и DD из показателей исходного договора. Столбцы 5 и 4 дают число '
           'пройденных первичных условий и достигнутых целей соответственно.','']
    def section(title,head):
        lines.extend(['', '## '+title, '', '| '+' | '.join(head)+' |',
                      '|---|'+'---:|'*(len(head)-1)])
    def append(row):
        lines.append('| '+' | '.join(str(q) for q in row)+' |')
    section('Все пути',['Путь','Входы','Снято','Sharpe','Год','DD','Дни','Мера','W5','5','4'])
    for row in t['scores']:
        gates=[row['gate_'+k] for k in ('sh','w5','positive','dd','measure')]
        append([row['book'],row['trades'],row['removed'],
                *(fmt(row[k]) for k in (*TARGET,'measure','w5')),
                sum(gates) if None not in gates else '—',
                sum(row['target_'+k] for k in TARGET)])
    groups=group(t['slices'],'book group label')
    clk=group(t['clock'],'book part')
    section('Деньги за R',['Путь','До платы','Плата','Net','Ставка','X','K'])
    for row in t['scores']:
        name=row['book']
        a=groups[name,'total','R']
        k=sum(clk[name,p]['k'] for p in ('R1','R2'))
        append([name,*(fmt(x*100) for x in (a['fee']+a['net'],a['fee'],a['net'],a['rf'],a['xs'],k))])
    section('Разности к обязательным контролям',['Пара','Часть','До платы','Δ платы','Δnet','ΔX','ΔK','Без переноса'])
    delta=group(t['differences'],'a b part')
    for prefix in ('','E_'):
        for name,controls in CONTROL.items():
            for other in [prefix+k for k in controls]+(['E_REF'] if prefix and name!='T' else []):
                a=prefix+name
                for p in ('R1','R2','R'):
                    d=delta[a,other,p]
                    append([a+'−'+other,p,*(fmt(d[k]*100) for k in ('gross','fee','net','xs','k','clean'))])
    lines.extend(['','Отрицательное Δ платы означает экономию. Последний столбец исключает '
                  'вынужденные дневные ночи и открытые дневные остатки. Вечерняя составляющая '
                  'остаётся. K относится к части входа после общего снятия 5% за весь R.'])
    names=['Q','T','A','AT','B','BI','C','CX','E_REF']
    for group_name,title in [('year','Годовой вклад net'),('t','Вклад net по бумагам')]:
        section(title,['Группа',*names])
        keys=sorted({k for _,g,k in groups if g==group_name})
        assert len(keys)==(7 if group_name=='year' else 17)
        for k in keys:
            append([k,*(fmt(100*groups[name,group_name,k]['net']) for name in names)])
    section('Доход от фактического открытия на единицу номинала',
            ['Путь','Покупки','Продажи','Среднее до платы, б.п.','Нужно, б.п.','После, б.п.',
             'Предельная плата за сторону, б.п.'])
    for k in ('Q','T','AT','A','BI','BN','BA','B','CH','CL','CX','C','E_REF'):
        v=groups[k,'total','R']
        n=v['buy']
        scale=17*D(10000)*2001/2000/n if n else None
        gross=v['net']+v['fee']
        rates=[fmt(x*scale) if scale else '—' for x in (gross,v['fee'],v['net'])]
        append([k,n,v['sell'],*rates,fmt(10000*gross/v['u']) if n else '—'])
    lines.extend(['','Отрицательная предельная плата означает убыток даже при отсутствии платы '
        'за сделки. Для прибыли потребовалась бы субсидия. Оборот включает '
        'только наблюдавшиеся сделки, без фиктивной продажи на правом краю.'])
    section('Сравнимые покупки в частях разработки',
           ['Строка','Часть','Покупки','Общие','Даты','Бумаги','Вес','Премия, б.п.',
            'Δa, б.п.','Δd, б.п.','Знак','Охват','Изъятия'])
    def joint(q,key):
        return ' / '.join(str(q[c+'_'+key]) for c in ('yes','no'))
    for q in t['support']:
        cuts=[x for x in t['exclusions'] if (x['book'],x['part'])==(q['book'],q['part'])]
        enough=[x for x in cuts if x['status']=='SUPPORTED']
        signs=[q[k] for k in ('sign','fresh_sign','exact_sign')]
        flag='—' if q['weight']==0 else ' / '.join('+' if x>0 else '−' if x<0 else '0' for x in signs)
        append([q['book'].replace('_',r'\_'),q['part'],joint(q,'raw_n'),joint(q,'matched_n'),
                joint(q,'matched_dates'),joint(q,'matched_tickers'),q['weight'],
                fmt(q['contrast']*10000) if q['weight'] else '—',fmt(q['a_gap']),fmt(q['d_gap']),
                flag,'да' if q['status']=='SUPPORTED' else 'нет',
                str(sum(x['sign']>0 for x in enough))+' / '+str(len(enough))+' / '+str(len(cuts))])
    lines.extend(['','[Имена сравнений](../CONTRAST04.md). В каждой паре чисел сначала принятые, '
        'затем отклонённые. В тройке знаков сначала исходная сумма фактического контроля, '
        'затем сложение с нуля и точная сумма двоичных слагаемых. В изъятиях последовательно '
        'даны число положительных при достаточном охвате, число с достаточным охватом и число '
        'всех пересчётов. Прочерк означает отсутствие оценки.'])
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    if sys.argv[1:]==['fixtures']:
        for name,pin in FIX.items():
            data=document(load(name,pin))
            assert 0<len(data.splitlines())<=500
            print(name,len(data.splitlines()))
    else:
        pin,=sys.argv[1:]
        text=document(load('R',pin))
        assert 0<len(text.splitlines())<=500
        with OUT.open('x') as out:
            out.write(text)
        assert OUT.read_text()==document(load('R',pin))
        print(len(text.splitlines()))
