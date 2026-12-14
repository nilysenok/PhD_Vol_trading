"""Format only registered summaries. Run on two verified B slice publications."""
from revision_market_verify import STATE, IDS, read, nested
import gzip
import json

PIN='10ed417dee11ed0479a1f366a29ce7d3fd5bad8d8b26eb899ccd654165738c38'


def data():
    root=STATE/'revision_counter_slices_01'
    log=[json.loads(line) for line in read(root/'journal.jsonl',PIN).splitlines()]
    assert [r['status'] for r in log]==['START','SAVED','SAVED','SUCCESS']
    l,r=[json.loads(gzip.decompress(read(root/(s['role']+'.json.gz'),s['sha256']))) for s in log[1:3]]
    nested(l,r)
    return l


def fmt(x,digits=3):
    return '—' if x is None else f'{x:.{digits}f}'


def show(x):
    print('# Д-212. Диагностические таблицы B по 12 книгам R')
    print("""
[Смысл и ограничения](revision_counter_report.md).
Все суммы до деления на 17 в долях, без годового приведения.
В колонках долей единица означает 100%. Прочерк — нет знаменателя.
Номер книги во всех таблицах одинаков.

```text""")
    for i,name in enumerate(IDS):
        print(i,name)
    print("""
Причина концентрации по сделкам
i p%  всего снято   top     K    доля+  ≤0 откр снятО""")
    for i,v in x.items():
        for p in ('1','5','10'):
            r=v['S'][p]
            print(i,p,r['n'],r['removed'],fmt(r['top']),fmt(r['k']),fmt(r['share']),
                  r['nonpositive_closed'],r['open'],r['open_removed'])
    print("""```

Доля+ — доля снятого в сумме положительных net. ≤0 означает
число снятых закрытых сделок с неположительным итогом.
Последние поля — число открытых и снятых открытых сделок.

## Предельная комиссия стороны, базисные пункты

```text
i  год   net   gross    rf     u    fee    xs   предел""")
    for i,v in x.items():
        for k,r in v['C'].items():
            print(i,k,*(fmt(r[f]) for f in ('net','gross','rf')),int(r['u']),
                  fmt(r['fee']),fmt(r['xs']),fmt(None if r['limit'] is None else r['limit']*10000,1))
    print("""```

## НЕДОСТИЖИМО. Продажа с полным знанием будущих открытий

По году входа. R1 до конца 2018, R2 с 2019. Строки всех
закрытых сделок, затем отрицательных, нулевых и положительных
по фактическому last. N число сделок, L число отрицательных,
B число из L с best>0. Доля B/L. Сдвиг цены до покупки
и прирост продажи не складываются.

```text
i часть знак  N   L   B  доля   last  best  gain  shift""")
    for i,v in x.items():
        for k,p in v['O'].items():
            for tag,r in [('все',p['closed'])]+[(s,p['signs'][q]) for s,q in
                                              zip('-0+',('negative','zero','positive'))]:
                print(i,k,tag,r['n'],r['negative'],r['best_positive_when_negative'],
                      *(fmt(r[f]) for f in ('share','last','best','gain')),fmt(r['shift']['total']))
    print('```')


if __name__=='__main__':
    show(dict(sorted(data().items(),key=lambda kv:int(kv[0]))))
