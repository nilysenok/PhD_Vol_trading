"""Reconcile and print matched path means from the 44 signed aggregates alone."""
from collections import defaultdict
from decimal import Decimal as D
from fractions import Fraction as Q
from audit06.aggregate import group
from audit07.groups import PARTS,LABELS,UNIT,BASE,SIDE
from audit07.panels import fmt,panel,render
from risk07.units import WARNING

STAGES=('before','kept','lost','weighted')
LOG='closing gap pre_open hit next_bar last queue before r_move from_r noon after_noon holding'.split()
CLOCK='prev_minutes gap_minutes opening_minutes hit_minutes wait_minutes hold_minutes visited missed'.split()
FLAGS='same_p same_o paid shift weekend skip positive j5 no7'.split()
FEATURES=LOG+CLOCK+FLAGS+'j r above after_j turn net'.split()
RETURN={'B','BR','B2'}
MAYBE={'noon','after_noon','holding','hold_minutes','missed'}
PIVOT={'r_move','from_r','r'}
EPS=D('2e-12')
WEEKDAYS={'R1':1043,'R2':783}
NAMES=('PROFILE','MOVEMENT','LIFETIME')


def close(x,y):
    # Compare in the units of the source. Time in minutes is scaled to days.
    assert abs(x-y)<=EPS,(x,y)


def validate(r):
    size=D(r['mass'])
    assert 0<=size<=r['n'] and (size==0)==(r['n']==0)
    assert 0<=r['tickers']<=min(17,r['n']) and 0<=r['dates']<=min(WEEKDAYS[r['part']],r['n'])
    pivot=r['basis'].removeprefix('E_') in RETURN
    for key in FEATURES:
        value,mass=r[key],D(r[key+'_mass'])
        assert mass.is_finite() and 0<=mass<=size+EPS and (mass==0)==(value is None)
        if key not in MAYBE:
            close(mass,0 if key in PIVOT and not pivot else size)
        if value is not None:
            assert D(value).is_finite()
            if key in FLAGS:
                assert -EPS<=value<=1+EPS
            if key in CLOCK:
                assert value>=0
    if not size:
        return
    assert 1-EPS<=r['j']<=5+EPS and 1-EPS<=r['above']<=6+EPS
    close(r['after_j']+1,r['above'])
    close(r['hit_minutes'],10*(6-r['j']))
    close(r['wait_minutes'],10)
    close(r['before'],sum(r[k] for k in LOG[1:7]))
    if pivot:
        assert 2-EPS<=r['r']<=r['j']-1+EPS
        close(r['hit'],r['r_move']+r['from_r'])
    sold=r['holding_mass']
    for k in ('hold_minutes','missed'):
        close(r[k+'_mass'],sold)
    assert r['after_noon_mass']<=min(sold,r['noon_mass'])+EPS
    if all(abs(r[k+'_mass']-size)<=EPS for k in ('noon','after_noon','holding')):
        close(r['noon']+r['after_noon'],r['holding'])
    close(r['turn'],D(float(UNIT))*(1+D(sold)/size))
    close(r['net'],D(float(UNIT*Q(r['nominal_money']))))


def cell_values(r,rows):
    """Use the exact lesser mass chosen for this stage. No date imputation."""
    stage=r['stage']
    use=[q for q in rows if stage=='before' or (q['mass']>0)==(stage!='lost')]
    assert sum(q['n'] for q in use)==r['n']
    assert len({q['ticker'] for q in use})==r['tickers']
    w='mass' if stage=='weighted' else 'n'
    m=sum(q[w] for q in use)
    assert m==r['mass']
    if not m:
        return dict(early=None,length=None)
    def mean(f):
        return D(sum(q[w]*f(q) for q in use))/m
    close(mean(lambda q:q['j']),r['j'])
    close(mean(lambda q:int(q['j']==5)),r['j5'])
    early=mean(lambda q:int(q['early']))
    assert 0<=early<=1
    length=mean(lambda q:q['length']) if r['label'].endswith('_R') else None
    return dict(early=early,length=length)


def split(raw,kept,lost,weighted):
    assert raw['n']==kept['n']+lost['n']
    assert all(kept[k]==weighted[k] for k in ('n','tickers','dates'))
    for k in FEATURES:
        m=k+'_mass'
        close(raw[m],kept[m]+lost[m])
        def total(x):
            return x[m]*(x[k] or 0)
        divisor=max(1,raw['mass'])*(1440 if k.endswith('_minutes') else 1)
        close((total(raw)-total(kept)-total(lost))/divisor,0)


def pairs(t):
    keys={(pre+key,p) for pre in ('','E_') for key in LABELS for p in PARTS}
    full=group(t['support'],'book part')
    shapes=group(t['shapes'],'book part side stage')
    assert set(full)==keys and len(shapes)==640
    parts=defaultdict(list)
    for c in t['cells']:
        assert (c['book'],c['part']) in keys and c['side'] in (0,1)
        assert Q(c['weight'])*c['n']==c['mass']==min(c['opposite'],c['n'])
        parts[c['book'],c['part'],c['side']].append(c)
    for name,p in sorted(keys):
        v=full[name,p]
        rows={}
        for i in (0,1):
            for step in STAGES:
                r=shapes[name,p,i,step]
                k=v['label']
                assert r['label']==k and r['basis']==('E_' if v['combined'] else '')+(
                    k[0] if i and k in BASE else SIDE[k])
                validate(r)
                extra=cell_values(r,parts[name,p,i])
                if step=='weighted':
                    assert r['mass']==v['weight']
                if step!='lost':
                    base=('raw' if step=='before' else 'matched')+str(i)+'_'
                    assert all(r[key]==v[base+key] for key in ('n','tickers','dates'))
                rows[i,step]=dict(r,**extra,share=D(r['dates'])/WEEKDAYS[p],
                                   turnover=r['turn']*r['mass'] if r['n'] else 0)
            split(*(rows[i,step] for step in STAGES))
        for step in STAGES:
            a,b=rows[1,step],rows[0,step]
            if step=='weighted':
                assert all(a[k]==b[k] for k in ('mass','early','length'))
                if a['mass']:
                    close(a['j'],b['j'])
            yield [name,p,step],a,b


def triple(a,b,k):
    x,y=a[k],b[k]
    scale=10000 if k in LOG else 1
    diff=None if x is None or y is None else x-y
    return ' / '.join(fmt(v*scale if v is not None else None,5) for v in (x,y,diff))


def document(title,detail,header,rows):
    out=['# С5‑07. '+title,'','[Отчёт](REPORT.md) · [Проверка](../shape07/METHOD.md) · '
         '[Опора](SUPPORT.md) · [Правила](../COMPARE07.md)','',WARNING,'',
         'В тройке даны сторона 1, сторона 0 и разность 1−0. Прочерк означает отсутствие оценки. '
         'Результаты относятся к состоявшимся покупкам указанного основания. '
         'До сопоставления берутся все покупки слоя (before), общие ячейки (kept) и выбывшие (lost) '
         'показаны без весов. На этапе weighted каждой ячейке с двух сторон дана меньшая '
         'из двух численностей. Даты и бумаги относятся к составу выборки без повторного счёта.','',
         detail]
    panel(out,'Пара Часть Этап '+header,rows)
    return render(out)


def pages(t):
    data=list(pairs(t))
    assert len(data)==320
    arows,brows,crows=[],[],[]
    for key,a,b in data:
        def show(fields):
            return [triple(a,b,k) for k in fields.split()]
        arows.append(key+[a['basis'],b['basis']]+show(
            'n mass dates share tickers early length j j5 above after_j hit_minutes'))
        brows.append(key+show(
            'closing gap pre_open r_mass r r_move from_r hit next_bar last queue before'))
        crows.append(key+show(
            'prev_minutes gap_minutes opening_minutes wait_minutes hold_minutes hold_minutes_mass '
            'visited missed noon_mass noon after_noon_mass after_noon holding turn turnover'))
    pages=[
        document('Состав и момент перехода',
            'Доля дат рассчитана от 1 043 и 783 будней. Ранний старт — доля открытий до 10:00. '
            'Длина в общих сессиях доступна для скользящих сравнений. j — номер первого закрытия '
            'выше границы, j5 — доля пятых. Над и после — число закрытий выше границы за первые '
            'шесть и строго после j. Продолжительность внутри бара неизвестна. Последний столбец '
            'измеряет минуты от первого перехода до 11:00. Каждое среднее имеет знаменатель W.',
            'База1 База0 Покупки W Даты Доля Бумаги Рано Длина j j5 Над После Минут',arows),
        document('Участки движения до покупки',
            'Средние логарифмы отношений цен в б.п. O — первое своё открытие, O₁ — открытие в 10:00. '
            '47 — закрытие последнего бара ядра накануне, P — последнее своё закрытие. '
            'У расчётов с возвратом r дана его масса Wr и средний номер. Два участка вокруг r '
            'в сумме дают O₁→j. Остальные средние имеют общую массу W из [состава](PROFILE.md). '
            'Цены до закрытия 6 доступны к решению. Открытие I и итог P→I становятся известны позже.',
            '47→P P→O O→O₁ Wr r O₁→r r→j O₁→j j→j+1 j+1→6 6→I P→I',brows),
        document('Ожидание, удержание и оборот',
            'Время в минутах. I — покупка, 14 — открытие в 12:10, S — продажа. Ход в б.п. по логарифмам. '
            'Wₛ — масса для времени удержания, пропущенных мест и I→S. Пропуски считаются по сетке '
            '10:00–19:00 будней. W₁ и W₂ даны отдельно для I→14 и 14→S. Бары — фактически пройденные. '
            'Оборот на покупку и общий оборот в единицах одного слота до деления на 17. '
            'Знаменатель остальных средних W из [состава](PROFILE.md). Продажа и её срок заранее неизвестны.',
            '47→P P→O O→O₁ 6→I I→S Wₛ Бары Пропуски W₁ I→14 W₂ 14→S Ход_I→S Оборот/вх Всего',crows)]
    return dict(zip((k+'.md' for k in NAMES),pages))
