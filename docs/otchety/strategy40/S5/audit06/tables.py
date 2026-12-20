"""Reproducible descriptive tables. Only the fixtures can be selected without a prior public audit."""
from collections import Counter
from decimal import Decimal as D
from fractions import Fraction as Q
import json
import os
import signal
import sys
from audit06 import aggregate as a, paths as x, public as p

PREVIOUS='f45fc0a3e2297fd6ce8a4918763c2bc7cc89040e859d3822fc3b31ba6859a35d'
DAY='Q TA AH GA A TB BY GB B TC GC C'.split()
BOOKS=['REF118','E_REF',*DAY,*['E_'+v for v in DAY]]
CENTRES=['A','B','C','E_A','E_B','E_C']
PARTS=('R1','R2')
YEARS=list(map(str,range(2015,2022)))


def fmt(v,k=4):
    if v is None:
        return '—'
    if isinstance(v,Q):
        v=D(v.numerator)/v.denominator
    v=D(v)
    s=f'{v:.{k}f}'
    if not D(s):
        s=f'{v:.3E}' if v else '0'
    return s.replace('.',',').replace('-','−')


def panel(page,header,rows):
    n=len(header)
    page+=['','| '+' | '.join(header)+' |','|---|'+'---:|'*(n-1)]
    for row in rows:
        assert len(row)==n,(header,row)
        page.append('| '+' | '.join(map(str,row))+' |')
    page.append('')


def document(lines):
    assert 0<len(lines)<500 and all(len(line)<1000 for line in lines)
    return ('\n'.join(lines).rstrip()+'\n').encode()


def selected(rows,**filters):
    return [r for r in rows if all(r[k]==v for k,v in filters.items())]


def flag(x):
    return '·' if x is None else '+' if x else '−'


def scorecard(t):
    scores=a.group(t['scores'],'book')
    clock=a.group(t['clock'],'book part')
    slices=a.group(t['slices'],'book group label')
    out=['# С5‑06. Полные книги и сроки','',
         '[Разбор](REPORT.md) · [Условные проверки](SUPPORT.md) · [Печать](../audit06/tables.py)','',
         '## Цели и требования','',
         'За год, просадка, прибыльные дни и экспозиция в процентах. '
         'Первые пять знаков — Sharpe, положительные годы, W5, просадка и мера к CTRL. '
         'Четыре цели — Sharpe, годовая доходность, просадка и прибыльные дни. '
         'Выше — число превосходящих книг в своей группе. Прочерк означает отсутствие оценки.']
    rows=[]
    for k in BOOKS:
        v=scores[k,]
        checks='sh positive w5 dd measure'.split()
        rows.append([k,v['trades'],*[fmt(v[f]) for f in ('sh','annual','dd','days','w5','measure','exposure')],
                     ''.join(flag(v['gate_'+i]) for i in checks),
                     ''.join(flag(v['target_'+i]) for i in a.FLOOR),
                     '—' if v['dominated'] is None else int(v['dominated'])])
    panel(out,['Книга','Входы','Sharpe','За год','DD','Дни','W5','Мера','Эксп.','Треб.','Цели','Выше'],rows)
    out+=['## По финансовой дате и части покупки','',
          'Вклады в п.п. Плата за загрузку вычтена в X один раз. В K снятие относится к части '
          'покупки, в reduced к дате списания. Clean исключает вынужденный перенос дня и его '
          'непроданный остаток. Край и перенос в R2 даны в сделках.']
    rows=[]
    for k in BOOKS:
        for part in PARTS:
            q=clock[k,part]
            rows.append([k,part,q['n'],fmt((q['net']+q['fee'])*100),
                        *[fmt(q[f]*100) for f in ('fee','net','funding','x','k','reduced','clean')],
                        q['censored'],q['rollover']])
    panel(out,['Книга','Часть','Входы','До платы','Комиссия','net','Загрузка','X','K',
               'reduced','Clean','Край','Перенос'],rows)
    out+=['## net по годам, п.п.','',
          'В каждом столбце финансовые даты своего года. В итогах до платы учтены выплаты.']
    rows=[]
    for k in BOOKS:
        v=slices[k,'total','R']
        rows.append([k,*[fmt(100*slices[k,'year',y]['net']) for y in YEARS],
                    fmt(100*(v['net']+v['fee'])),fmt(100*v['net']),fmt(100*v['xs'])])
    panel(out,['Книга',*YEARS,'До платы','net','X'],rows)
    out+=['## Как менялся дневной путь','',
          'Средние логарифмические изменения × 10 000. От 47 до P — последняя часть прошлой '
          'сессии. От P до O — разрыв до первого открытия FULL. До исполнения в 12:10 '
          'движение не принадлежит покупателю. Последнее изменение I→S только по проданным.']
    rows=[]
    for k in CENTRES:
        for part in PARTS:
            q=selected(t['path'],book=k,part=part)
            def value(f):
                n=x.total(q,f+'_n')
                return fmt(10000*x.total(q,f+'_sum')/n,2) if n else '—'
            rows.append([k,part,a.count(q),*[value(f) for f in ('closing',*a.LEGS)],
                         a.count(q,'holding_n'),value('holding')])
    panel(out,['Книга','Часть','День','47→P','P→O','O→1','1→c₁','c₁→c₆','c₆→c₁₁','c₁₁→c₁₂',
               'c₁₂→I','Продано','I→S'],rows)
    out+=['## Две кассы','',
          'Сначала все заявки, принятые и покупки. Дефицит — нехватка резерва в полной книге. '
          'В кассе без пополнения показаны отказы по принятым заявкам, потери исполненных '
          'покупок и оставшиеся покупки. Суммы по всем слотам.']
    rows=[]
    for k in [*CENTRES,'E_REF']:
        for kind in (['DAY','NIGHT'] if k.startswith('E_') and k!='E_REF' else
                     ['NIGHT'] if k=='E_REF' else ['DAY']):
            q=selected(t['reserve'],book=k,kind=kind)
            rows.append([k,'Вечер' if kind=='NIGHT' else 'День',
                         *[a.count(q,i) for i in ('n','accepted','wanted','need_full',
                                                 'reserve_denied','denied','strict')]])
    panel(out,['Книга','Тип','Все','Принято','Куплено','Дефицит','Отказы','Потери','Осталось'],rows)
    return document(out)


def support(t):
    groups=a.group(t['support'],'book part')
    records=[]
    out=['# С5‑06. Сопоставление на купленных контролях','',
         '[Разбор](REPORT.md) · [Сравнения](../CONTRAST06.md) · [Единицы](../strict06/UNITS.md)','',
         'Первой указана выбранная сторона 1, второй — 0. Приведены численности до и после '
         'сопоставления, даты и бумаги после пересечения. Общая масса — сумма минимумов '
         'численностей. Δ в б.п. номинала. Знаки по исходному результату, при сложении с нуля '
         'и при точном сложении. Прочерк означает отсутствие оценки. В вычёркиваниях '
         'показаны доля с опорой в виде счёта и число положительных устойчивых среди них.']
    for needed in (True,False):
        out+=['','## '+('Обязательные' if needed else 'Дополнительные')+' сравнения']
        rows=[]
        for (k,part),q in sorted(groups.items()):
            if bool(q['required'])!=needed:
                continue
            def size(pre,key):
                return '/'.join(str(q[f'{pre}{i}_{key}']) for i in (1,0))
            fold=selected(t['exclusions'],book=k,part=part)
            assert len(fold)==(21 if part=='R1' else 20)
            kept=[v for v in fold if v['status']=='SUPPORTED']
            positive=sum(v['agreement'] and v['sign']>0 for v in kept)
            change=sum((v['status']=='SUPPORTED')!=(q['status']=='SUPPORTED') for v in fold)
            rows.append([k,part,size('raw','n'),size('matched','n'),size('matched','dates'),
                         size('matched','tickers'),q['weight'],flag(q['status']=='SUPPORTED'),
                         fmt(q['contrast']*10000 if q['weight'] else None),
                         ''.join({None:'·',1:'+',-1:'−',0:'0'}[q[c]] for c in ('sign','fresh','exact')),
                         f'{len(kept)}/{len(fold)}',positive,change])
            records.append((len(fold),len(kept),positive,change))
        assert len(rows)==(44 if needed else 36)
        panel(out,['Отбор','Часть','До','После','Даты','Бумаги','Масса','Опора','Δ','Знаки',
                   'С опорой','Из них +','Смена опоры'],rows)
    out+=['## Препятствия','',
          'Случаи по всем маскам могут пересекаться. В потерях каждый ключ учтён один раз '
          'по первому препятствию. Осталось — число ключей после данного шага.']
    steps=a.group(t['funnel'],'part step')
    rows=[]
    for i in range(10):
        a1,a2=[steps[q,i] for q in PARTS]
        assert a1['cause']==a2['cause']
        rows.append([a1['cause'],*[v[c] for v in (a1,a2) for c in ('failures','lost','left')]])
    panel(out,['Условие','Случаи R1','Потери R1','Осталось R1','Случаи R2','Потери R2','Осталось R2'],rows)
    out+=['## Право и деньги','',
          'Приведена разность к TA, BY или TC той же формы в п.п. Флаг денег требует '
          'прохождения всех оснований. Книги без покупок указаны отдельно.']
    rows=[]
    for q in t['stage']:
        rows.append([q['book'],q['part'],q['required'],f"{q['sufficient']}/{q['eligible']}",
                     *[fmt(100*q[k]) for k in ('net','x','k','clean')],flag(q['money']),
                     q['failed'] or '∅',q['no_fills'] or '∅'])
    panel(out,['Книга','Часть','Условия','Опора','Δnet','ΔX','ΔK','Δclean','Деньги','Провалы','Пустые'],rows)
    totals=list(map(sum,zip(*records)))
    assert totals[0]==1640
    return document(out),totals


def pairs(t):
    dif=a.group(t['differences'],'a b part')
    s=a.group(t['slices'],'book group label')
    clk=a.group(t['clock'],'book part')
    assert len(dif)==186
    ordered=x.PRIMARY+x.AUX+[('E_'+k,'E_REF') for k in DAY if k not in x.MONEY]+[('E_'+k,k) for k in DAY]
    assert len(ordered)==len(set(ordered))==62
    out=['# С5‑06. Что дало изменение правила','',
         '[Разбор](REPORT.md) · [Полные книги](TABLES.md) · [Печать](../audit06/tables.py)','',
         'Из первой книги вычитается вторая. Суммы в п.п. Плюс в столбце экономии соответствует '
         'меньшей комиссии. Набор из четырёх знаков в каждой части проверяет Δnet > 0, '
         'ΔX > 0, ΔK ≥ 0 и Δclean > 0. Флаги описывают числа, для оценки ещё нужны покупки. '
         'Последние 21 строка поясняют связь с собственным днём или вечером.']
    count=0
    peak=D(0)
    def near(l,r):
        nonlocal peak,count
        d=abs(l-r)
        assert d<D('2e-12'),(l,r)
        count+=1
        peak=max(peak,d)
    def money(k,g,label,field):
        return s[k,g,label][field]
    for title,subset in [('Основные 25',ordered[:25]),('Дополнительные 16',ordered[25:41]),
                         ('Сопоставление режимов',ordered[41:])]:
        out+=['','## '+title]
        rows=[]
        for i,j in subset:
            flags=[]
            for part in ('R1','R2','R'):
                z=dif[i,j,part]
                tag='part' if part!='R' else 'total'
                def delta(k):
                    return money(i,tag,part,k)-money(j,tag,part,k)
                for k in ('net','xs','fee','rf','u','forced','open_day'):
                    near(delta(k),z[k])
                near(sum(delta(k) for k in ('gn','gi','b','dv')),z['gross'])
                near(z['clean'],delta('net')-delta('forced')-delta('open_day'))
                near(z['k'],sum(clk[i,r]['k']-clk[j,r]['k'] for r in PARTS if r==part or part=='R'))
                if part!='R':
                    flags.append(''.join(map(flag,[z['net']>0,z['xs']>0,z['k']>=0,z['clean']>0])))
            rows.append([i+'−'+j,fmt(z['gross']*100),fmt(-z['fee']*100),fmt(z['net']*100),
                         fmt(z['xs']*100),fmt(z['k']*100),fmt(z['clean']*100),*flags])
        panel(out,['Пара','До платы','Экономия','Δnet','ΔX','ΔK','Δclean','R1','R2'],rows)
    assert count==1860
    return document(out),dict(count=count,peak=str(peak))


def build(t):
    report=scorecard(t)
    groups,effects=support(t)
    contrasts,checks=pairs(t)
    pages={'TABLES.md':report,'SUPPORT.md':groups,'PAIRS.md':contrasts}
    return pages,dict(sha={k:a.digest(v) for k,v in pages.items()},effects=effects,checks=checks,
                      lines={k:len(v.splitlines()) for k,v in pages.items()})


def authenticated(mode,sha):
    path=a.HERE/('public_fixtures_01.jsonl' if mode=='fixtures' else 'review01.jsonl')
    rows=list(map(a.decode,a.read(path,sha).splitlines()))
    assert rows[0]['event']=='START' and rows[0]['mode']==mode and rows[0]['code']==p.pins()
    assert rows[-1]['event']=='SUCCESS' and all(v['calls']==0 for v in rows)
    tags=list(a.FIX) if mode=='fixtures' else ['R']
    assert [v['event'] for v in rows]==['START']+['MASKS','PAIR']*len(tags)+['SUCCESS']
    assert [v['mode'] for v in rows[2::2]]==tags
    return rows[0]['pin'],{r['mode']:r for r in rows if r['event']=='PAIR'}


def run(mode,num,sha):
    if not __debug__ or num!='01' or mode not in ('fixtures','R'):
        raise ValueError('scope')
    if mode=='fixtures':
        assert sha==PREVIOUS
    assert len(sha)==64 and all(t in '0123456789abcdef' for t in sha)
    def code():
        return dict(audit=p.pins(),printer=a.digest((a.HERE/'tables.py').read_bytes()))
    frozen=code()
    log=a.HERE/('tables_fixtures_01.jsonl' if mode=='fixtures' else 'tables_R_01.jsonl')
    with log.open('x') as out:
        p.emit(out,'START',code=frozen,mode=mode,pin=sha,num=num,publications=a.FIX if mode=='fixtures' else None)
        try:
            auth,checks=authenticated(mode,sha)
            prior=0
            for key,ref in checks.items():
                if mode=='R':
                    t,n=p.public(auth)
                else:
                    t,prior=a.load(key,a.FIX[key],prior)
                    n=None
                assert p.fingerprint(t)==ref['input_sha']
                x.audit_masks(t,n)
                pages,result=build(t)
                assert p.fingerprint(t)==ref['input_sha']
                if mode=='R':
                    assert all(not os.path.lexists(p.HOME/k) for k in pages)
                    for k,v in pages.items():
                        path=p.HOME/k
                        with path.open('xb') as f:
                            assert f.write(v)==len(v)
                            f.flush()
                            os.fsync(f.fileno())
                        a.read(path,result['sha'][k])
                p.emit(out,'PRINT',case=key,**result,written=len(pages) if mode=='R' else 0)
            assert mode=='R' or prior==7393280
            assert code()==frozen and authenticated(mode,sha)==(auth,checks)
        except BaseException as e:
            p.emit(out,'INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',reason=repr(e)[:800])
            raise
        p.emit(out,'SUCCESS',cases=len(checks))
    print(a.digest(log.read_bytes()))


if __name__=='__main__':
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    run(*sys.argv[1:])
