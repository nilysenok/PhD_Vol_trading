"""Recompute the identities and print the three-round tables using only the signed review receipt."""
from decimal import Decimal as D
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
S5=HERE.parent
UNIT=Fraction(float(Fraction(2000,2001)))
DATES={'R1':1008,'R2':757,'R':1765}
AXES=('sh','annual','dd','days')
NUM=(D('1.28'),D('1.8'),D('-1.9'),D('57.8'))


def printnum(x,places=4):
    if x is None:
        return '—'
    v=D(x)
    s=f'{v:.{places}f}'
    if not D(s):
        s='0' if not v else f'{v:.2E}'
    return s.replace('.',',').replace('-','−')


def panel(page,headers,rows):
    fields=headers.split()
    page+=['','| '+' | '.join(fields)+' |','|---|'+'---:|'*(len(fields)-1)]
    for row in rows:
        assert len(row)==len(fields)
        page.append('| '+' | '.join(map(str,row))+' |')
    page.append('')


def read(pin):
    b=(HERE/'triple01.jsonl').read_bytes()
    assert hashlib.sha256(b).hexdigest()==pin
    rows=list(map(json.loads,b.splitlines()))
    assert all(r['calls']==0 for r in rows) and len(rows)==261
    assert [r['event'] for r in rows[:2]]==['START','PINS']
    assert rows[-1]['event']=='SUCCESS' and rows[-1]['pairs']==180
    assert all(hashlib.sha256((HERE/k).read_bytes()).hexdigest()==v for k,v in rows[0]['code'].items())
    books={(r['round'],r['raw']):r for r in rows if r['event']=='BOOK'}
    pairs=[r for r in rows if r['event']=='PAIR']
    assert len(books)==78 and len(pairs)==180
    return books,pairs,rows[-1]


def verify(books,pairs,summary):
    # Independent arithmetic uses rational numbers, including a different factoring of the identity.
    checks=0
    worst=0
    def same(x,y):
        nonlocal checks,worst
        if x is None or y is None:
            assert x is y
        else:
            d=abs(Fraction(x)-Fraction(y))
            assert d<Fraction(2,10**12),(x,y)
            worst=max(d,worst)
        checks+=1
    for (n,k),row in books.items():
        assert row['targets']==sum(D(row[f])>=v for f,v in zip(AXES,NUM))
        u,v,w=[row['parts'][p] for p in DATES]
        for field in ('n','net','exp','fee','rf','xs','k','active','entry_net','carry_net'):
            same(Fraction(u[field])+Fraction(v[field]),w[field])
        for r in (u,v,w):
            same(Fraction(r['net'])-Fraction(r['rf']),r['xs'])
            same(Fraction(r['entry_net'])-Fraction(r['entry_out']),r['k'])
    for row in pairs:
        p=row['part']
        def amounts(name,f):
            def val(k):
                return Fraction(books[row['round'],k]['parts'][p][f])
            if '+' in name:
                return sum(map(val,name.split('+')))
            if '−' in name:
                a,b=name.split('−')
                return val(a)-val(b)
            return val(name)
        def pair(f):
            return [amounts(row[k],f) for k in ('source','other')]
        for field in ('n','net','gross','fee','exp','xs','k','active','entry_net','carry_net'):
            a,b=pair(field)
            same(a-b,row[field])
        if row['role']=='composition':
            continue
        i,j=pair('n')
        x,y=pair('entry_net')
        left,right=pair('exp')
        freq=(i-j)*(x*j+y*i)/(2*i*j) if min(i,j)>0 else None
        same(freq,row['frequency'])
        same(x-y-freq if freq is not None else None,row['rate'])
        for key,f in (('adj','net'),('adjx','xs')):
            a,b=pair(f)
            same((a*right-b*left)/max(left,right) if min(left,right)>0 else None,row[key])
        for k,r,count in [('r1',x,i),('r0',y,j)]:
            same(170000*r/count/UNIT if count>0 else None,row[k])
    for g in summary['groups']:
        candidates=[q for q in books.values() if q['family']==g['family'] and (g['scope']=='all' or
                    q['raw'] in ('A','B','C','E_A','E_B','E_C','E_REF'))]
        def beats(a,b):
            order=[D(a[f])-D(b[f]) for f in AXES]
            return min(order)>=0 and max(order)>0
        assert {k for vec in g['front'] for k in vec}=={
            q['name'] for q in candidates if not any(beats(z,q) for z in candidates)}
        assert g['count']==len(candidates) and g['unique']==len({r['data'] for r in candidates})
        for f,v in zip(AXES,NUM):
            b=g['best'][f]
            same(b['value'],max(D(q[f]) for q in candidates))
            same(b['gap'],max(0,v-D(b['value'])))
    return checks,float(worst)


def pp(x):
    return printnum(100*D(x)) if x is not None else '—'


def number(q,k):
    return int(D(q[k]))


def frequency(records):
    page=['# С5. Частота, средний результат и загрузка в 04–06','',
          '[Пересмотр](../REVISION06.md) · [Определения](TRIPLE.md) · [Журнал](triple01.jsonl)','',
          'r₁ и r₀ — средние после комиссии на покупку в б.п. номинала по части входа. F — вклад числа покупок, U — вклад разницы средних.',
          'Денежные разности в п.п. портфеля. На дату Δnet = F + U − перенос = Δgross + сбережённая комиссия.',
          'Знаки показаны до округления. Прочерк означает отсутствие оценки. У 05 отдельно показана разница добавок к N.',
          'Строки С5 с вечерней книгой используют префикс E_. У E_REF во всех трёх опытах одна роль.']
    for role,caption in [('direct','Прямой контроль'),('broad','Общее основание'),
                         ('again','05. Приращения к первой попытке'),('evening','Изменение относительно вечера')]:
        page+=['','## '+caption]
        rows=[]
        for q in records:
            if q['role']!=role:
                continue
            tag=f"{q['round']:02d}/{q['source']} vs {q['other']}"
            rows.append([tag,q['part'],number(q,'n1'),number(q,'n0'),printnum(q['r1']),printnum(q['r0']),
                pp(q['frequency']),pp(q['rate']),pp(q['carry_net']),pp(q['gross']),pp(-D(q['fee'])),
                pp(q['net']),pp(q['xs']),pp(q['k']),pp(q['adj']),pp(q['adjx'])])
        panel(page,'Сравнение Часть n₁ n₀ r₁ r₀ F U Перенос Δgross Сбережено Δnet ΔX ΔK net_равн X_равн',rows)
    return page


def books_table(books,pairs,overview):
    page=['# С5. Результаты всех 78 назначений и изменения совмещённой книги','',
          '[Пересмотр](../REVISION06.md) · [Определения](TRIPLE.md) · [Журнал](triple01.jsonl)','',
          'Числа за R. Год, просадка, прибыльные дни и средняя загрузка в процентах. Net, X и K в п.п. портфеля.',
          'Y и M показывают число положительных и нулевых итогов за 7 лет и 84 месяца. Y₀ — прибыльные годы до комиссии.',
          'Сначала указано число выполненных целей из четырёх, затем число пройденных первичных требований из пяти.']
    rows=[]
    for q in books.values():
        w=q['parts']['R']
        rows.append([q['name'],number(w,'n'),*[printnum(q[f]) for f in AXES],q['targets'],q['gates'],
                     printnum(w['load']),*[pp(w[f]) for f in ('net','xs','k')],printnum(w['unit']),
                     w['year_gross'],*[('/'.join(map(str,w[f][:2]))) for f in ('year','month')]])
    panel(page,'Книга Покупок Sharpe Год DD Дни Цели Допуск Загрузка Net X K Б.п./вход Y₀ Y M',rows)
    page+=['## Прирост к собственному вечеру и остаток к раздельной сумме','',
           'Δактивных — число дополнительных пар бумага-дата с ненулевой экспозицией. ΔE — изменение суммы',
           'дневной доли занятого капитала, в единицах капитала за день. Следующий столбец — изменение',
           'средней загрузки в п.п. Последние пять столбцов показывают E_ минус E_REF минус дневная книга.',
           'Изменение K включает общее ранжирование, X учитывает плату за капитал.']
    parts=[]
    for q in pairs:
        if q['role']!='evening':
            continue
        r,=[v for v in pairs if v['role']=='composition' and all(v[k]==q[k] for k in ('round','part','book'))]
        parts.append([f"{q['round']:02d}/{q['source']}",q['part'],number(q,'n'),number(q,'active'),
                     printnum(q['exp']),pp(D(q['exp'])/DATES[q['part']]),pp(q['net']),pp(q['xs']),pp(q['k']),
                     number(r,'n'),number(r,'active'),pp(r['net']),pp(r['xs']),pp(r['k'])])
    panel(page,'Книга Часть Δвходов Δактивных ΔE Δзагрузки Δnet ΔX ΔK n_ост Актив_ост net_ост X_ост K_ост',parts)
    page+=['## Фронты и совпадения','',
           'В скобках число различных наборов по всем сводкам. На фронте равные векторы соединены знаком равенства.',
           'У центров в совместной группе присутствует E_REF. Для каждого показателя даны лучший результат и недобор до цели.']
    rows=[]
    for q in overview['groups']:
        rows.append([q['family'],q['scope'],f"{q['count']} ({q['unique']})",q['passed'],
                     ', '.join(' = '.join(group) for group in q['front']),
                     *[printnum(q['best'][f]['value'])+' / '+printnum(q['best'][f]['gap']) for f in AXES]])
    panel(page,'Группа Охват Всего Целей_4 Фронт Sharpe Год DD Дни',rows)
    page.append('Равные наборы сводок вне отметок семьи и доминирования')
    page+=['']+['* '+', '.join(group) for group in overview['duplicates']]
    return page


def main(pin,mode):
    if not __debug__ or mode not in ('write','verify'):
        raise ValueError('write or verify')
    books,pairs,summary=read(pin)
    checks,peak=verify(books,pairs,summary)
    pages={'FREQUENCY.md':frequency(pairs),'BOOKS.md':books_table(books,pairs,summary)}
    for filename,page in pages.items():
        assert len(page)<500 and max(map(len,page))<1000
        target=HERE/filename
        raw=('\n'.join(page).rstrip()+'\n').encode()
        if mode=='write':
            with target.open('xb') as f:
                assert f.write(raw)==len(raw)
        assert raw==target.read_bytes()
        print(filename,len(page),hashlib.sha256(raw).hexdigest())
    print(checks,peak)


if __name__=='__main__':
    main(*sys.argv[1:])
