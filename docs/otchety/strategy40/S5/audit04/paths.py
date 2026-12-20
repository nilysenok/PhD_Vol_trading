"""Readable audit trail from published aggregates, no execution or market access."""
import json
import re
import sys
from decimal import Decimal as D
from aggregate import S5,FIX,load,read,group,edges
from effects import partition,review
from tables import fmt,CONTROL

OUTPUT=S5/'report04/DECOMPOSITION.md'


def document(t):
    edges(t,None)
    effects=partition(t)
    main={(prefix+k,prefix+g) for prefix in ('','E_') for k,v in CONTROL.items() for g in v}
    main.update(('E_'+k,'E_REF') for k in 'ABC')
    assert len(main)==31
    money=group(t['differences'],'a b part')
    slices=group(t['slices'],'book group label')
    pairs={(a,b) for a,b,r in money}
    assert len(pairs)==58 and main<=pairs
    lines=['# С5‑04. Из чего складываются разности','',
           '[Отчёт](REPORT.md) · [Имена](FORMAT.md) · [Расчёт](../audit04/effects.py) · '
           '[Печать](../audit04/paths.py) · [Источник](published504_R_01.jsonl)','',
           'Все денежные вклады в п.п. за указанный период. Разность первой книги и второй. '
           'Сначала по части покупки, затем по дате денежной проводки. Положительные изменения '
           'платы и ставки уменьшают итог. Малые расхождения сохранены в показательной записи.']
    def section(label,detail,names):
        lines.extend(['','## '+label,'',detail,'','| '+' | '.join(names)+' |',
                      '|---|---|'+'---:|'*(len(names)-2)])
    def append(a,b,p,values):
        lines.append('| '+' | '.join([a+'−'+b,p,*[fmt(x*100) for x in values]])+' |')
    section('От отбора до финансовой даты',
            'Первые пять столбцов вкладов используют дневные сделки до пересечения страт. '
            'На совпавших решениях в одиночном сравнении возможна только разность округлений. '
            'В парном сравнении принятие и отказ означают решение только первой и только второй '
            'ветви соответственно. Доступ включает пороги готовности A, B и C и числовые края. '
            'В прочие входят общие ответы в парах и пропуск исполнения. '
            'К сумме прибавлены изменение вечерних входов и поправка от переноса, равная −transfer. '
            'Окончательное X получено вычитанием изменения ставки. '
            'Для восстановления A, B или C к Q сложить разность к T с T−Q внутри режима.',
            ['Сравнение','Часть','Принятие','Отказ','Доступ','Занятость','Прочие','Вечер',
             'Перенос','Δnet','Δставки','ΔX'])
    for (a,b,p),v in effects.items():
        d=money[a,b,p]
        append(a,b,p,[v[k] for k in ('chosen','rejected','access','occupancy','other','evening','calendar')]
                    +[d['net'],d['rf'],d['xs']])
    def gross(group,title):
        section(title,
                'Разрывы цен открытия к предыдущему закрытию разделены на междневные '
                'и внутридневные. Вклад от открытия до закрытия восстановлен из slices. '
                'После вычета платы получен Δnet. Далее ΔK по дате входа за вычетом '
                'лучших 5% всей книги и разность reduced по финансовым датам. '
                'В R они совпадают с точностью сверки. У каждого контроля свой набор изъятий.',
                ['Сравнение','Часть','Между днями','Внутри дня','Открытие → закрытие','Выплаты',
                 'До платы','Δплаты','Δnet','ΔK','Δreduced'])
        for a,b in sorted(group):
            for p in ('R1','R2','R'):
                d=money[a,b,p]
                kind='total' if p=='R' else 'part'
                cols=['gn','gi','b','dv']
                g=[slices[a,kind,p][k]-slices[b,kind,p][k] for k in cols]
                assert abs(sum(g)-d['gross'])<=D('2e-12')
                append(a,b,p,g+[d[k] for k in ('gross','fee','net','k','reduced')])
    gross(main,'31 основная пара')
    gross(pairs-main,'27 дополнительных пар')
    text='\n'.join(lines)+'\n'
    assert len(text.splitlines())<=500 and sum(s.startswith('| ') for s in lines)==233
    return text


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    arg,=sys.argv[1:]
    if arg=='fixtures':
        for name,pin in FIX.items():
            trial=load(name,pin)
            review(trial)
            text=document(trial)
            print(name,len(text.splitlines()))
    else:
        assert re.fullmatch('[a-f0-9]{64}',arg)
        first,end=map(json.loads,read(S5/'audit04'/'review01.jsonl',arg).splitlines())
        assert end['event']=='SUCCESS' and first['event']=='START' and first['calls']==end['calls']==0
        data=load('R',first['sha'])
        print(review(data))
        text=document(data)
        with OUTPUT.open('x') as out:
            out.write(text)
        assert OUTPUT.read_text()==document(load('R',first['sha']))
        print(len(text.splitlines()))
