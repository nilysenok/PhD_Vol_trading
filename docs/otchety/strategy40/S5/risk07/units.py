"""Reissue only the two incorrectly labelled columns from signed fractions."""
from decimal import Decimal as D
from audit07.panels import SLOT,close,fmt,selected,marginal,panel,render
from audit07.files import digest

LINKS=' · '.join(f'[{r}](UNIT_{r}.md)' for r in ('R','R1','R2'))
WARNING=('**Поправка к MARGIN.** В исходных приложениях столбцы net/вх и X/вх напечатаны '
         'в долях при подписи «б.п.». Для базисных пунктов используйте пересчёт до округления '
         'в приложениях '+LINKS+'. Все остальные столбцы сохраняют свои единицы.')


def unit(r,key):
    n=r['n']
    a=r['unit_'+key]
    if n==0:
        assert a is None and r['nominal']==0
        return '—'
    assert n>0 and r['nominal']>0 and a is not None
    close(D(r['nominal'])/17,n*SLOT/17)
    close(D(a)*r['nominal']/17,D(r[key])/17)
    scaled=D(a)*10000
    y=fmt(scaled,6)
    printed=D(y.replace('−','-').replace(',','.'))
    assert abs(printed-scaled)<=D('5e-7')
    assert abs(scaled-D(r[key])*10000/r['nominal'])<D('2e-8')
    return y


def corrected(t,region,signatures):
    page,=marginal(t,region).items()
    source,raw=page
    assert source=='MARGIN_'+region+'_1.md' and digest(raw)==signatures[source]
    lines=[(i,r.strip('|').split(' | ')) for i,r in enumerate(raw.decode().splitlines(),1)
           if r.startswith('| ') and not r.startswith('| Центр ')]
    entries={}
    for q in selected(t['margins'],part=region,axis='entry'):
        name=tuple(q[k] for k in ('a','b','kind','state','reason_left','reason_right'))
        z=entries.setdefault(name,{})
        assert q['side'] not in z
        z[q['side']]=q
    assert len(lines)==len(entries)>0
    out=['# С5‑07. Удельные результаты после входа за '+region,'',
         '[Разбор](REPORT.md) · [Исходная страница]('+source+') · [Проверка](../risk07/METHOD.md)','',
         WARNING,'','Исходный SHA‑256 '+digest(raw)+'.',
         'Номер — строка Markdown. Сначала центр, затем контроль. Две суммы в б.п. на номинал '
         'получены умножением исходной доли на 10⁴. Прочерк означает отсутствие покупки '
         'на этой стороне. Бары, переносы, цензура и часы относятся к части покупки. '
         'Показано суммарное время всех позиций до продажи либо последней оценки, '
         'одновременные позиции по разным бумагам считаются каждая отдельно.']
    rows=[]
    for ((a,b,kind,status,l,r),values),(i,cells) in zip(sorted(entries.items()),lines):
        assert len(cells)==23 and set(values)=={1,0}
        cells=[v.strip() for v in cells]
        labels=[a,b,kind,status,l+'/'+r]
        assert cells[:5]==labels
        def twins(fn):
            return '/'.join(str(fn(values[s])) for s in (1,0))
        assert cells[8]==twins(lambda v:v['n'])
        for h,f in zip((20,21),('net','x')):
            assert cells[h]==twins(lambda v:fmt(v['unit_'+f]))
        rows.append([f'[{i}]({source}#L{i})',*labels,cells[8],
                     twins(lambda v:unit(v,'net')),twins(lambda v:unit(v,'x')),
                     *[twins(lambda v:v[k]) for k in ('bars','rolled','censored','occupied_dates')],
                     twins(lambda v:fmt(D(v['minutes'])/60,2))])
    panel(out,'Стр. Центр Контроль Вид Группа Причины n net/вх X/вх Баров Перенос Край Занято_дат Часы',rows)
    return render(out)
