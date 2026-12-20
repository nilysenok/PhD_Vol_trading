"""Generate printable tables solely from authorized, hash-checked public S5-03 aggregates."""
from decimal import Decimal as D
from pathlib import Path
from aggregate import load,group,S5

PIN='73d4fd87f5c7b990378f8d67b7be2e6ad2ac160520566731000c45d476ca54d1'
OUT=S5/'report03/TABLES.md'
MAIN=('A','B','C')
TARGET=('sh','annual','dd','days')


def fmt(x):
    return f'{x:.4f}'.replace('.',',').replace('-','−')


def document(t):
    lines=['# С5‑03. Полные таблицы результатов','',
           '[Отчёт](REPORT.md) · [Сводки](FORMAT.md) · [Источник](published503_R_01.jsonl) · '
           '[Построение](../audit03/tables.py)','',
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
        append([row['book'],row['trades'],row['removed'],
                *(fmt(row[k]) for k in (*TARGET,'measure','w5')),
                sum(row['gate_'+k] for k in (*('sh','w5','positive'),'dd','measure')),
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
        for name in MAIN:
            for other in [prefix+name+'R',prefix+name+'P',prefix+'Q']+(['E_REF'] if prefix else []):
                a=prefix+name
                for p in ('R1','R2','R'):
                    d=delta[a,other,p]
                    append([a+'−'+other,p,*(fmt(d[k]*100) for k in ('gross','fee','net','xs','k','clean'))])
    lines.extend(['','Отрицательное Δ платы означает экономию. Последний столбец исключает '
                  'вынужденные дневные ночи и открытые дневные остатки. Вечерняя составляющая '
                  'остаётся. K относится к части входа после общего снятия 5% за весь R.'])
    names=['Q','A','AR','B','BR','C','CR','E_REF']
    for group_name,title in [('year','Годовой вклад net'),('t','Вклад net по бумагам')]:
        section(title,['Группа',*names])
        keys=sorted({k for _,g,k in groups if g==group_name})
        assert len(keys)==(7 if group_name=='year' else 17)
        for k in keys:
            append([k,*(fmt(100*groups[name,group_name,k]['net']) for name in names)])
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    source=load('R',PIN)
    text=document(source)
    with OUT.open('x') as out:
        out.write(text)
    assert OUT.read_text()==document(load('R',PIN))
    print(len(text.splitlines()))
