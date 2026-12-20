"""Publish extreme conditional contrasts without reconstructing individual trades."""
import json
from fractions import Fraction as Q
from audit06.aggregate import group
from audit07.panels import fmt,panel,render,sign
from audit07.groups import PARTS,LABELS,YEARS,MANDATORY

ORDER=('sign','fresh','exact')


def exact(row):
    if not row['weight']:
        assert row['means'] is row['agreement'] is row['contrasts'] is None
        assert all(row[k] is None for k in ORDER)
        return None
    a,b=([Q(x) for x in z] for z in json.loads(row['means']))
    assert len(a)==len(b)==3
    d=tuple(y-x for x,y in zip(a,b))
    terms,=json.loads(row['contrasts'])
    assert tuple(Q(*map(int,pair)) for pair in terms['ratios'])==d
    signs=[(x>0)-(x<0) for x in d]
    assert signs==terms['signs']==[row[k] for k in ORDER]
    assert (len(set(signs))==1)==row['agreement']
    return d


def summarize(base,omit):
    all_d=exact(base)
    values={k:exact(q) for k,q in omit.items()}
    mult=len(omit)-1
    assert sum(q['weight'] for q in omit.values())==mult*base['weight']
    live={k:v for k,v in values.items() if v is not None}
    good={k:v for k,v in live.items() if omit[k]['status']=='SUPPORTED'}
    fields=[]
    for i in range(3):
        value=all_d[i] if all_d else None
        assert sum(omit[k]['weight']*v[i] for k,v in live.items())==mult*base['weight']*(value or 0)
        counts='/'.join(str(sum((v[i]>0)-(v[i]<0)==s for v in good.values())) for s in (1,0,-1))
        def endpoint(fn):
            if not good:
                return '—'
            top=fn(v[i] for v in good.values())
            keys=sorted(k for k,v in good.items() if v[i]==top)
            key=keys[0]+(f'×{len(keys)}' if len(keys)>1 else '')
            return key+' '+fmt(top*10000,7)
        fields.append([sign(value),counts,endpoint(min),endpoint(max)])
    return len(good),len(live)-len(good),len(omit)-len(live),fields


def report(t):
    out=['# С5‑07. Устойчивость после изъятия года или бумаги','',
         '[Разбор](REPORT.md) · [Массы](SUPPORT.md) · [Проверка](../narrative07/omissions.py)','',
         'Ось Г означает год, Б — бумагу. Для каждого расчёта показаны знак на всей части и '
         'числа положительных, нулевых и отрицательных разностей на достаточных изъятиях. '
         'Порог задан отдельно для каждой стороны. Нулевой вес оставляет оценку пустой. '
         'В строках с недостаточной опорой исходный знак при положительной массе сохраняется.',
         '', 'Для минимума и максимума D на достаточных изъятиях указаны удалённое имя или год и '
         'разность в б.п. на номинал. При равенстве дан первый ключ по алфавиту и число совпадений. '
         'У каждой оси сумма произведений массы на D по изъятиям равна полному произведению '
         'с множителем на единицу меньше числа изъятий.']
    full=group(t['support'],'book part')
    omitted=group(t['exclusions'],'book part excluded')
    tickers=sorted({q['t'] for q in t['ticker_year']})
    assert len(tickers)==17 and len(omitted)==1640 and len(full)==80
    for pre,title in [('', 'День'),('E_', 'Совмещение с вечером')]:
        out+=['## '+title]
        rows=[]
        for tag in sorted(LABELS):
            k=pre+tag
            for p in PARTS:
                r=full[k,p]
                for code,keys in [('Г',YEARS[p]),('Б',tickers)]:
                    choices={x:omitted[k,p,x] for x in keys}
                    ok,short,empty,fields=summarize(r,choices)
                    rows.append([k,p,'да' if tag in MANDATORY else 'доп.',code,ok,short,empty,
                                 *[x for f in fields for x in f]])
        panel(out,('Метка Часть Обяз. Ось Хватает Мало Пусто Нак. Знаки Мин Макс '
                   'С_нуля Знаки Мин Макс Точно Знаки Мин Макс'),rows)
    return render(out)
