"""Chronological and matched annual results. Inputs are signed summary values only."""
from decimal import Decimal as D
from fractions import Fraction as Q
from audit06.aggregate import group
from audit07.panels import fmt,panel,render,SLOT,REG
from narrative07.masks import PAIRS,YEARS

PARTS=(('R1',4),('R2',3),('R',7))
QUANT=D(100)/17


def near(x,y):
    assert abs(D(x)-D(y))<D('2e-12'),(x,y)


def bp(amount,n):
    return fmt(D(amount)*10000/(n*SLOT),5) if n else '—'


def margin(x,pieces):
    assert x['axis']=='entry' and all(q['state'] in ('COMMON','NEITHER','LOST') for q in pieces)
    def total(side,state,key):
        return sum((q[key] for q in pieces if q['side']==side and q['state']==state),D(0))
    n,m=x['left_n'],x['right_n']-x['left_n']
    assert n==total(1,'COMMON','n')==total(0,'COMMON','n')
    assert m==total(0,'LOST','n') and n>=0 and m>=0
    kept=[]
    lost=[]
    for f in ('gross','fee','net','rf','x'):
        a,b=[total(i,'COMMON',f) for i in (1,0)]
        c=total(0,'LOST',f)
        near(x['left_'+f]/D(17),a/17)
        near(x['right_'+f]/D(17),(b+c)/17)
        if f in ('gross','fee','net'):
            near(a/17,b/17)
        if f=='net':
            near(x['delta']/D(17),-c/17)
        if f=='x':
            dx=x['left_x']-x['right_x']
            near(dx/17,(a-b-c)/17)
            allocation=a-b
        kept.append(bp(a,n))
        lost.append(bp(c,m))
    pct=100*Q(x['ratio_exact']) if x['ratio_exact'] is not None else None
    if pct is not None:
        near(D(pct.numerator)/pct.denominator*x['delta']/1700,x['saved']/D(17))
    else:
        assert not x['delta']
    return [n,m,*kept,*lost,*[fmt(x[f]*QUANT,6) for f in ('gross','saved','delta')],fmt(pct,3),
            fmt(allocation*QUANT,6),fmt(dx*QUANT,6)]


def annual(a,b):
    profit,load=[q['net'] for q in (a,b)],[q['exp'] for q in (a,b)]
    fee,net,x=[(a[c]-b[c])*100 for c in ('fee','net','xs')]
    saved=-fee
    gross=net-saved
    near((a['gn']+a['gi']+a['b']+a['dv'])-(b['gn']+b['gi']+b['b']+b['dv']),gross/100)
    same=None
    if min(load)>0:
        same=100*min(load)*(profit[0]/D(load[0])-profit[1]/D(load[1]))
    return [a['buy'],b['buy'],fmt(load[0],5),fmt(load[1],5),
            *map(lambda s:fmt(s,6),(gross,saved,net,x,same))]


def report(t):
    out=['# С5‑07. Состав результата и пропущенные покупки','',
         '[Разбор](REPORT.md) · [Сопоставление](EXCHANGE.md) · [Расчёт](../narrative07/money.py)','',
         'Год определён по финансовой дате. Загрузка дана суммой долей занятости за год. '
         'Вал, экономия комиссии, net и X приведены как разность в п.п. портфеля, первая книга минус вторая. '
         'Последний столбец сравнивает net при меньшей суммарной загрузке. Это пересчёт пропорций '
         'по итогам года. Он не задаёт доступный заранее размер позиции.']
    grid=group(t['slices'],'book group label')
    rows=[]
    for a,b in PAIRS.items():
        for k,r in [(a,b),('E_'+a,'E_REF')]:
            for y in YEARS:
                l,h=[grid[name,'year',y] for name in (k,r)]
                rows.append([k,r,y,*annual(l,h)])
    panel(out,'Книга База Год n₁ n₀ Зан₁ Зан₀ Вал Экономия Δnet ΔX Δnet_равн',rows)
    out+=['## Вложенные правила','',
          'По дате покупки при полном резерве. Вечерние позиции входят в обе совмещённые книги. '
          'В обеих группах вал, комиссия, net, плата за капитал и X показаны в б.п. на купленный номинал. '
          'Группа 1 содержит оставленные покупки с распределённой платой левой книги. Группа 0 — покупки '
          'правой книги, исключённые более узким правилом. Числа покупок относятся к фактическому составу. '
          'Условные средние на общем наборе приведены в [SUPPORT](SUPPORT.md).','',
          'Далее вал, экономия, Δnet, сдвиг X общих покупок от перераспределения платы и весь ΔX — в п.п. '
          'Доля экономии в Δnet дана в процентах. Она может выходить за диапазон от 0 до 100. '
          'Тождество Δnet = −net исключённых требует того же размера, общих входов и исходов. '
          'При отказах по кассе состав общих покупок может измениться.']
    e=group(t['exchange'],'a b part axis')
    rows=[]
    for pre in ('','E_'):
        for a,b in PAIRS.items():
            for part in REG:
                k=pre+a,pre+b,part,'entry'
                items=[z for z in t['margins'] if (z['a'],z['b'],z['part'],z['axis'])==k]
                rows.append([*k[:3],*margin(e[k],items)])
    panel(out,'Книга База Часть n₁ n₀ Вал₁ К₁ net₁ П₁ X₁ Вал₀ К₀ net₀ П₀ X₀ Вал Экономия Δnet Доля Сдвиг ΔX',rows)
    return render(out)


def capacity(t):
    out=['# С5‑07. Движение до и после доступного входа','',
         '[Разбор](REPORT.md) · [Путь](TIMING.md) · [Доступные цены](UPPER.md)','',
         'Решение принято на закрытии шестого бара в 11:00. К этому моменту известны прошлое закрытие P и цена шестого закрытия. '
         'Вход I возможен с открытия восьмого бара в 11:10, его цена и факт исполнения в решение не входят. '
         'P→6, 6→I и P→I — средние логарифмы в б.п. на состоявшихся покупках. Они не оценивают все права. '
         'Ни один из этих участков не приносит доход книге до входа. На пустой группе средних нет.','',
         'Дальше указаны фактические покупки на год, вал, комиссия, net, плата и X после I на дневную '
         'покупку в б.п. на номинал. В совмещённых книгах показана только дневная часть и её плата '
         'при совместном владении. Дата определяется входом. У цензурированной позиции учтена оценка.']
    g=group(t['targets'],'book part axis')
    rows=[]
    alt=[]
    for pre in ('','E_'):
        for a in PAIRS:
            name=pre+a
            for part,years in PARTS:
                z=g[name,part,'entry']
                n=z['buys']
                items=[q for q in t['path'] if q['book']==name and part in ('R',q['part'])]
                assert sum(q['n'] for q in items)==n
                def amount(k):
                    assert sum(q[k+'_n'] for q in items)==n
                    return sum((q[k+'_sum'] for q in items),D(0))
                before,queue=amount('before'),amount('queue')
                near(amount('net')/17,z['net']/D(17))
                moves=[fmt(10000*v/n,5) if n else '—' for v in (before-queue,queue,before)]
                rows.append([name,part,z['rights'],n,z['censored'],*moves,fmt(D(n)/years,3),
                             *[bp(z[k],n) for k in ('gross','fee','net','rf','x')]])
                target=D('0.018')*17*years
                near(z['target'],target)
                price=z['night_gross']
                night=price-z['night_fee']
                near(z['pre_gap'],price+z['upper_gross']-target)
                near(z['net_gap'],night+z['upper_net']-target)
                alt.append([name,part,z['sold_candidates'],z['held_net'],
                            *[bp(v,n) for v in (target-price,z['upper_gross'],target-night,z['upper_net'])],
                            *[fmt(v*QUANT,5) for v in (target,night,z['net'],z['pre_gap'],z['net_gap'])]])
    panel(out,'Книга Часть Права n Ценз. P→6 6→I P→I n/год Вал К net П X',rows)
    out+=['## Верхняя оценка при известных после входа ценах','',
          'Возможность продажи и сохранение исходной оценки в варианте наибольшего net подсчитаны '
          'по каждой покупке. Сохраняются входы, размеры и все последующие права. Максимум до платы '
          'и максимум net выбираются отдельно. Это оценка с будущими ценами, она не является сигналом.',
          '', 'Потребность в вале, его максимум, необходимый net и его максимум даны в б.п. на покупку '
          'с учётом уже полученного вечера на соответствующей основе. Последние пять колонок в п.п. '
          'Зазор равен верхней оценке дня с вечером за вычетом цели 1,8% за каждый год.']
    panel(out,'Книга Часть Продажа Оценка Вал_нужен Вал_max net_нужен net_max Цель Вечер_net День_net Зазор_вал Зазор_net',alt)
    return render(out)
